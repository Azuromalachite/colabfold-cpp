// omm's relax: AlphaFold2's amber relax (alphafold/relax: PDBFixer's cleaning, amber99sb, heavy-atom restraints, L-BFGS,
// the violation-driven outer loop) natively. This file: a structure read from PDB, its amber99sb System built from the
// generated tables (amber99sb.inc, gen_amber99sb.py: every term OpenMM's createSystem makes, given per residue), and
// a double-precision energy on the host (the reference the GPU's is held to).
#pragma once
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
#include <arm_neon.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include "amber99sb.inc"

namespace omm_relax {

[[noreturn]] inline void fail(const std::string& m) { throw std::runtime_error("omm relax: " + m); }

// ---- a structure: chains of residues of named atoms (positions in nm)
struct Atom { std::string name, element; double x[3]; double bfactor = 0; };
struct Residue { std::string name, chain, id; std::vector<Atom> atoms; int find(const std::string& n) const { for (size_t k = 0; k < atoms.size(); k++) if (atoms[k].name == n) return k; return -1; } };
struct Structure { std::vector<std::vector<Residue>> chains; };

inline bool finiteCoordinates(const Atom& a) {
    return std::isfinite(a.x[0]) && std::isfinite(a.x[1]) && std::isfinite(a.x[2]);
}

inline std::string_view trimView(std::string_view s) noexcept {
    size_t a = 0, b = s.size();
    while (a < b && s[a] == ' ') ++a;
    while (b > a && s[b - 1] == ' ') --b;
    return s.substr(a, b - a);
}
inline std::string trim(const std::string& s) {
    const std::string_view v = trimView(s);
    return std::string(v.data(), v.size());
}

// one alternate location a residue: the highest mean occupancy, ties to the first in name order (templates.h
// chosenAltLocs); the residue takes the kept conformer's name. `tags`: an entry an atom, in the structure's order
struct AltTag { std::string alt, resName; double occupancy; };
inline void keepOneAltLoc(Structure& s, const std::vector<AltTag>& tags) {
    size_t totalAtoms = 0;
    for (const auto& ch : s.chains) for (const Residue& R : ch) totalAtoms += R.atoms.size();
    if (tags.size() < totalAtoms) fail("alt-loc tags shorter than structure atom count");
    struct OccAcc { double sum = 0.0, mean = 0.0; int count = 0; };
    size_t at = 0;
    for (auto& ch : s.chains) for (Residue& R : ch) {
        const size_t from = at; at += R.atoms.size();
        std::map<std::string, OccAcc> sum;
        for (size_t k = from; k < at; k++) {
            if (!std::isfinite(tags[k].occupancy)) fail("non-finite occupancy");
            if (!tags[k].alt.empty()) {
                auto& e = sum[tags[k].alt];
                e.sum += tags[k].occupancy;
                const int n = ++e.count;
                e.mean = e.mean * ((double)(n - 1) / (double)n) + tags[k].occupancy / (double)n;
            }
        }
        if (sum.empty()) continue;
        std::string best;
        double top = 0.0;
        bool hasBest = false;
        for (const auto& [alt, e] : sum) {
            const double mean = std::isfinite(e.sum) ? (e.sum / e.count) : e.mean;
            if (!hasBest || mean > top) { hasBest = true; best = alt; top = mean; }
        }
        std::vector<Atom> kept;
        for (size_t k = from; k < at; k++) if (tags[k].alt.empty() || tags[k].alt == best) { kept.push_back(R.atoms[k - from]); if (!tags[k].alt.empty()) R.name = tags[k].resName; }
        R.atoms = std::move(kept);
    }
}

inline bool cifStartsWithCIView(std::string_view s, const char* prefix) noexcept {
    size_t n = 0;
    while (prefix[n]) ++n;
    if (s.size() < n) return false;
    for (size_t i = 0; i < n; ++i)
        if (std::tolower((unsigned char)s[i]) != std::tolower((unsigned char)prefix[i])) return false;
    return true;
}

inline bool cifEqCIView(std::string_view s, const char* word) noexcept {
    size_t n = 0;
    while (word[n]) ++n;
    return s.size() == n && cifStartsWithCIView(s, word);
}

inline bool cifStartsWithCI(const std::string& s, const char* prefix) { return cifStartsWithCIView(s, prefix); }

inline bool cifEqCI(const std::string& s, const char* word) { return cifEqCIView(s, word); }

// Exact IEEE-754 binary64 fast path (Clinger 1990 Theorem 1: <=15 sig digits and <=10^15 frac are exact
// in binary64, so a single signed division is 0-ULP correctly rounded across all 4 rounding modes).
inline bool tryParseFixedDoubleRelax(std::string_view sv, double& out) noexcept {
    static constexpr double kPow10[16] = {
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15};
    const size_t n = sv.size();
    if (n == 0 || n > 24) return false;
    size_t i = 0;
    bool neg = false;
    if (sv[i] == '-') { neg = true; ++i; }
    else if (sv[i] == '+') { ++i; }
    uint64_t mant = 0;
    int sig = 0, frac = 0;
    bool seenDot = false, anyDigit = false;
    for (; i < n; ++i) {
        const unsigned char c = (unsigned char)sv[i];
        const unsigned d = (unsigned)(c - '0');
        if (d < 10u) {
            anyDigit = true;
            if (sig > 0 || d != 0u) {
                if (++sig > 15) return false;
                mant = mant * 10u + d;
            }
            if (seenDot) {
                if (++frac > 15) return false;
            }
        } else if (c == '.' && !seenDot) {
            seenDot = true;
        } else {
            return false;
        }
    }
    if (!anyDigit) return false;
    const double num = neg ? -(double)mant : (double)mant;
    out = frac == 0 ? num : num / kPow10[frac];
    return true;
}

inline double parseFiniteNumberView(std::string_view raw, const char* what) {
    const std::string_view t = trimView(raw);
    if (t.empty()) fail(std::string("missing ") + what);
    double fast = 0.0;
    if (tryParseFixedDoubleRelax(t, fast)) return fast;
    char stackBuf[64];
    std::string heapBuf;
    const char* cstr = nullptr;
    if (t.size() < sizeof(stackBuf)) {
        std::memcpy(stackBuf, t.data(), t.size());
        stackBuf[t.size()] = '\0';
        cstr = stackBuf;
    } else {
        heapBuf.assign(t.data(), t.size());
        cstr = heapBuf.c_str();
    }
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(cstr, &end);
    if (end == cstr || *end != '\0' || errno == ERANGE || !std::isfinite(v))
        fail(std::string("non-finite ") + what + ": " + std::string(t));
    return v;
}

inline double parseFiniteNumber(const std::string& raw, const char* what) {
    return parseFiniteNumberView(raw, what);
}

inline bool isCifText(const std::string& text) {
    const char* cur = text.data();
    const char* const end = cur + text.size();
    while (cur < end) {
        const void* nl = std::memchr(cur, '\n', (size_t)(end - cur));
        const char* lineEnd = nl ? (const char*)nl : end;
        size_t len = (size_t)(lineEnd - cur);
        if (len > 0 && cur[len - 1] == '\r') --len;
        const std::string_view l(cur, len);
        cur = nl ? lineEnd + 1 : end;
        size_t a = 0;
        while (a < len && (l[a] == ' ' || l[a] == '\t')) ++a;
        if (a == len || l[a] == '#') continue;
        if ((len >= 6 && std::memcmp(l.data(), "ATOM  ", 6) == 0) ||
            (len >= 6 && std::memcmp(l.data(), "HETATM", 6) == 0)) return false;
        size_t b = len;
        while (b > a && (l[b - 1] == ' ' || l[b - 1] == '\t')) --b;
        const std::string_view t = l.substr(a, b - a);
        if (cifStartsWithCIView(t, "data_")) return true;
        if (cifEqCIView(t, "loop_") ||
            (cifStartsWithCIView(t, "loop_") && (t[5] == ' ' || t[5] == '\t' || t[5] == '#'))) return true;
        if (cifStartsWithCIView(t, "_atom_site.")) return true;
    }
    return false;
}

inline Structure readCif(const std::string& text) {
    Structure s;
    std::vector<std::string> cols, curRow;
    enum { SCAN, LOOP_COLS, LOOP_DATA } state = SCAN;
    auto colOf = [&](const char* name) -> int {
        for (size_t i = 0; i < cols.size(); ++i) if (cifEqCIView(cols[i], name)) return (int)i;
        return -1;
    };
    auto isLoopStopView = [](std::string_view tok, bool quoted) noexcept {
        if (quoted || tok.empty()) return false;
        return tok[0] == '_' || cifEqCIView(tok, "loop_") || cifEqCIView(tok, "stop_") || cifEqCIView(tok, "global_") ||
               cifStartsWithCIView(tok, "data_") || cifStartsWithCIView(tok, "save_");
    };
    std::string lastChain, lastRes;
    bool haveChain = false;
    int cGroup = -1, cAtom = -1, cElem = -1, cComp = -1, cChain = -1, cSeq = -1, cIns = -1, cX = -1, cY = -1, cZ = -1, cB = -1, cModel = -1, cAlt = -1, cOcc = -1;
    std::vector<AltTag> tags;
    bool anyAlt = false;
    size_t totalAtoms = 0;
    std::string firstModel;
    auto emitRowView = [&](auto&& fieldAt) {
        if (cGroup >= 0) {
            const std::string_view g = fieldAt(cGroup);
            if (g != "ATOM" && g != "HETATM") return;
        }
        if (cModel >= 0) {
            const std::string_view m = fieldAt(cModel);
            if (firstModel.empty()) firstModel.assign(m.data(), m.size());
            else if (m != firstModel) return;
        }
        Atom a;
        const std::string_view nm = fieldAt(cAtom);
        a.name.assign(nm.data(), nm.size());
        a.x[0] = parseFiniteNumberView(fieldAt(cX), "mmCIF Cartn_x") * 0.1;
        a.x[1] = parseFiniteNumberView(fieldAt(cY), "mmCIF Cartn_y") * 0.1;
        a.x[2] = parseFiniteNumberView(fieldAt(cZ), "mmCIF Cartn_z") * 0.1;
        if (cB >= 0) {
            const std::string_view bf = fieldAt(cB);
            a.bfactor = (bf != "." && bf != "?") ? parseFiniteNumberView(bf, "mmCIF B_iso_or_equiv") : 0.0;
        } else {
            a.bfactor = 0.0;
        }
        if (cElem >= 0) {
            const std::string_view el = fieldAt(cElem);
            if (el != "." && el != "?") a.element.assign(el.data(), el.size());
        }
        if (a.element.empty()) {
            for (char c : a.name) if (std::isalpha((unsigned char)c)) { a.element.assign(1, c); break; }
        }
        const std::string_view chain = fieldAt(cChain);
        const std::string_view seq = trimView(fieldAt(cSeq));
        char insCh = ' ';
        if (cIns >= 0) {
            const std::string_view ins = fieldAt(cIns);
            if (ins != "." && ins != "?") insCh = ins.empty() ? ' ' : ins[0];
        }
        char ridBuf[32];
        std::string ridHeap;
        std::string_view ridView;
        if (seq.size() <= 4) {
            const size_t pad = 4 - seq.size();
            for (size_t k = 0; k < pad; ++k) ridBuf[k] = ' ';
            std::memcpy(ridBuf + pad, seq.data(), seq.size());
            ridBuf[4] = insCh;
            ridView = std::string_view(ridBuf, 5);
        } else if (seq.size() == 5 && insCh == ' ') {
            ridView = seq;
        } else if (seq.size() < sizeof(ridBuf)) {
            std::memcpy(ridBuf, seq.data(), seq.size());
            size_t rlen = seq.size();
            if (insCh != ' ') ridBuf[rlen++] = insCh;
            ridView = std::string_view(ridBuf, rlen);
        } else {
            ridHeap.assign(seq.data(), seq.size());
            if (insCh != ' ') ridHeap.push_back(insCh);
            ridView = ridHeap;
        }
        const std::string_view rname = fieldAt(cComp);
        if (!haveChain || chain != lastChain) {
            s.chains.emplace_back();
            lastChain.assign(chain.data(), chain.size());
            haveChain = true;
            lastRes.clear();
        }
        if (ridView != lastRes) {
            Residue r;
            r.name.assign(rname.data(), rname.size());
            r.chain.assign(chain.data(), chain.size());
            r.id.assign(ridView.data(), ridView.size());
            s.chains.back().push_back(std::move(r));
            lastRes.assign(ridView.data(), ridView.size());
        }
        s.chains.back().back().atoms.push_back(std::move(a));
        double occ = 1.0;
        if (cOcc >= 0) {
            const std::string_view os = fieldAt(cOcc);
            if (os != "." && os != "?") occ = parseFiniteNumberView(os, "mmCIF occupancy");
        }
        std::string_view alt;
        if (cAlt >= 0) {
            const std::string_view av = fieldAt(cAlt);
            if (av != "." && av != "?") alt = av;
        }
        if (!alt.empty() && !anyAlt) {
            anyAlt = true;
            tags.resize(totalAtoms, AltTag{"", "", 1.0});
        }
        if (anyAlt) {
            tags.push_back({std::string(alt.data(), alt.size()), std::string(rname.data(), rname.size()), occ});
        }
        ++totalAtoms;
    };
    bool done = false, inSemi = false;
    std::string semiBuf;
    auto feed = [&](std::string_view tok, bool quoted) {
        if (done) return;
        if (state == SCAN) {
            if (!quoted && cifEqCIView(tok, "loop_")) { state = LOOP_COLS; cols.clear(); }
            return;
        }
        if (state == LOOP_COLS) {
            if (!quoted && !tok.empty() && tok[0] == '_') { cols.emplace_back(tok.data(), tok.size()); return; }
            if (!quoted && cifEqCIView(tok, "loop_")) { cols.clear(); return; }
            if (cols.empty() || !cifStartsWithCIView(cols[0], "_atom_site.")) {
                state = SCAN; cols.clear();
                return;
            }
            cGroup = colOf("_atom_site.group_PDB");
            cAtom = colOf("_atom_site.auth_atom_id"); if (cAtom < 0) cAtom = colOf("_atom_site.label_atom_id");
            cElem = colOf("_atom_site.type_symbol");
            cComp = colOf("_atom_site.auth_comp_id"); if (cComp < 0) cComp = colOf("_atom_site.label_comp_id");
            cChain = colOf("_atom_site.auth_asym_id"); if (cChain < 0) cChain = colOf("_atom_site.label_asym_id");
            cSeq = colOf("_atom_site.auth_seq_id"); if (cSeq < 0) cSeq = colOf("_atom_site.label_seq_id");
            cIns = colOf("_atom_site.pdbx_PDB_ins_code");
            cX = colOf("_atom_site.Cartn_x"); cY = colOf("_atom_site.Cartn_y"); cZ = colOf("_atom_site.Cartn_z");
            cB = colOf("_atom_site.B_iso_or_equiv");
            cModel = colOf("_atom_site.pdbx_PDB_model_num");
            cAlt = colOf("_atom_site.label_alt_id"); cOcc = colOf("_atom_site.occupancy");
            if (cAtom < 0 || cComp < 0 || cChain < 0 || cSeq < 0 || cX < 0 || cY < 0 || cZ < 0)
                fail("mmCIF _atom_site loop is missing required columns");
            state = LOOP_DATA;
            curRow.clear();
            curRow.reserve(cols.size());
        }
        if (state == LOOP_DATA) {
            if (isLoopStopView(tok, quoted)) {
                if (!curRow.empty()) fail("mmCIF _atom_site loop ended with an incomplete row");
                done = true;
                return;
            }
            curRow.emplace_back(tok.data(), tok.size());
            if (curRow.size() == cols.size()) {
                emitRowView([&](int col) -> std::string_view { return curRow[(size_t)col]; });
                curRow.clear();
            }
        }
    };
    const char* cur = text.data();
    const char* const end = cur + text.size();
    std::string_view rowBuf[64];
    while (!done && cur < end) {
        const void* nl = std::memchr(cur, '\n', (size_t)(end - cur));
        const char* lineEnd = nl ? (const char*)nl : end;
        size_t n = (size_t)(lineEnd - cur);
        if (n > 0 && cur[n - 1] == '\r') --n;
        const char* const l = cur;
        cur = nl ? lineEnd + 1 : end;
        size_t i = 0;
        if (inSemi) {
            if (n > 0 && l[0] == ';') {
                inSemi = false;
                feed(semiBuf, true);
                semiBuf.clear();
                i = 1;
            } else {
                if (!semiBuf.empty()) semiBuf += '\n';
                semiBuf.append(l, n);
                continue;
            }
        } else if (n > 0 && l[0] == ';') {
            inSemi = true;
            semiBuf.assign(l + 1, n - 1);
            continue;
        }
        // Fast zero-alloc single-line row path inside LOOP_DATA when curRow is empty and row fits stack buffer.
        if (state == LOOP_DATA && curRow.empty() && cols.size() <= 64) {
            size_t rc = 0, p = i;
            bool fastOk = true;
            while (p < n) {
                while (p < n && (l[p] == ' ' || l[p] == '\t')) ++p;
                if (p >= n || l[p] == '#') break;
                if (l[p] == '\'' || l[p] == '"') {
                    const char q = l[p++];
                    const size_t start = p;
                    while (p < n && !(l[p] == q && (p + 1 == n || l[p + 1] == ' ' || l[p + 1] == '\t'))) ++p;
                    if (p >= n) fail("mmCIF has an unterminated quoted string");
                    if (rc >= 64) { fastOk = false; break; }
                    rowBuf[rc++] = std::string_view(l + start, p - start);
                    ++p;
                } else {
                    const size_t start = p;
                    while (p < n && l[p] != ' ' && l[p] != '\t') ++p;
                    const std::string_view tok(l + start, p - start);
                    if (isLoopStopView(tok, false) || rc >= 64) { fastOk = false; break; }
                    rowBuf[rc++] = tok;
                }
            }
            if (fastOk && rc == cols.size()) {
                emitRowView([&](int col) -> std::string_view { return rowBuf[col]; });
                continue;
            }
            if (fastOk && rc == 0) continue;
        }
        while (!done && i < n) {
            while (i < n && (l[i] == ' ' || l[i] == '\t')) ++i;
            if (i >= n || l[i] == '#') break;
            if (l[i] == '\'' || l[i] == '"') {
                const char q = l[i++];
                const size_t start = i;
                while (i < n && !(l[i] == q && (i + 1 == n || l[i + 1] == ' ' || l[i + 1] == '\t'))) ++i;
                if (i >= n) fail("mmCIF has an unterminated quoted string");
                feed(std::string_view(l + start, i - start), true);
                ++i;
            } else {
                const size_t start = i;
                while (i < n && l[i] != ' ' && l[i] != '\t') ++i;
                feed(std::string_view(l + start, i - start), false);
            }
        }
    }
    if (inSemi) fail("mmCIF has an unterminated semicolon text field");
    if (!done && state == LOOP_DATA && !curRow.empty())
        fail("mmCIF _atom_site loop ended with an incomplete row");
    if (anyAlt) keepOneAltLoc(s, tags);
    return s;
}

inline Structure readPdb(const std::string& text) {
    if (isCifText(text)) return readCif(text);
    Structure s;
    std::string lastChain, lastRes;
    bool haveChain = false;
    bool seenModel = false;
    std::vector<AltTag> tags;
    bool anyAlt = false;
    size_t totalAtoms = 0;
    const char* cur = text.data();
    const char* const end = cur + text.size();
    while (cur < end) {
        const void* nl = std::memchr(cur, '\n', (size_t)(end - cur));
        const char* lineEnd = nl ? (const char*)nl : end;
        size_t len = (size_t)(lineEnd - cur);
        if (len > 0 && cur[len - 1] == '\r') --len;
        const char* const l = cur;
        cur = nl ? lineEnd + 1 : end;

        if ((len >= 6 && l[0] == 'M' && std::memcmp(l, "MODEL ", 6) == 0) ||
            (len == 5 && l[0] == 'M' && std::memcmp(l, "MODEL", 5) == 0)) {
            if (seenModel) throw std::runtime_error("multiple MODEL records: split the PDB before relaxation");
            seenModel = true;
        }
        const bool isAtom = (len >= 4 && l[0] == 'A' && std::memcmp(l, "ATOM", 4) == 0);
        const bool isHet = !isAtom && (len >= 6 && l[0] == 'H' && std::memcmp(l, "HETATM", 6) == 0);
        if (!isAtom && !isHet) {
            if (len >= 3 && l[0] == 'T' && std::memcmp(l, "TER", 3) == 0) { haveChain = false; lastRes.clear(); }
            continue;
        }
        if (len < 54) fail("a short ATOM record: " + std::string(l, len));
        Atom a;
        const std::string_view nm = trimView(std::string_view(l + 12, 4));
        a.name.assign(nm.data(), nm.size());
        a.x[0] = parseFiniteNumberView(std::string_view(l + 30, 8), "PDB coordinate") * 0.1;
        a.x[1] = parseFiniteNumberView(std::string_view(l + 38, 8), "PDB coordinate") * 0.1;
        a.x[2] = parseFiniteNumberView(std::string_view(l + 46, 8), "PDB coordinate") * 0.1;
        const std::string_view occRaw = len > 54 ? trimView(std::string_view(l + 54, std::min<size_t>(6, len - 54))) : std::string_view();
        const double occ = occRaw.empty() ? 1.0 : parseFiniteNumberView(occRaw, "PDB occupancy");
        const std::string_view bRaw = len > 60 ? trimView(std::string_view(l + 60, std::min<size_t>(6, len - 60))) : std::string_view();
        a.bfactor = bRaw.empty() ? 0.0 : parseFiniteNumberView(bRaw, "PDB B-factor");
        const std::string_view el = len > 76 ? trimView(std::string_view(l + 76, std::min<size_t>(2, len - 76))) : std::string_view();
        if (!el.empty()) a.element.assign(el.data(), el.size());
        else { for (char c : a.name) if (std::isalpha((unsigned char)c)) { a.element.assign(1, c); break; } }
        const std::string_view chain(l + 21, 1);
        const std::string_view rid(l + 22, 5);
        const std::string_view rname = trimView(std::string_view(l + 17, 3));
        if (!haveChain || chain != lastChain) {
            s.chains.emplace_back();
            lastChain.assign(chain.data(), chain.size());
            haveChain = true;
            lastRes.clear();
        }
        if (rid != lastRes) {
            Residue r;
            r.name.assign(rname.data(), rname.size());
            r.chain.assign(chain.data(), chain.size());
            r.id.assign(rid.data(), rid.size());
            s.chains.back().push_back(std::move(r));
            lastRes.assign(rid.data(), rid.size());
        }
        s.chains.back().back().atoms.push_back(std::move(a));
        const bool hasAlt = (l[16] != ' ');
        if (hasAlt && !anyAlt) {
            anyAlt = true;
            tags.resize(totalAtoms, AltTag{"", "", 1.0});
        }
        if (anyAlt) {
            tags.push_back({hasAlt ? std::string(1, l[16]) : std::string(), std::string(rname.data(), rname.size()), occ});
        }
        ++totalAtoms;
    }
    if (anyAlt) keepOneAltLoc(s, tags);
    return s;
}

inline void formatPdbResId(const std::string& raw, char out[6]) {
    auto cleanChar = [](char c) -> char {
        const unsigned char uc = (unsigned char)c;
        return (uc >= 0x20 && uc <= 0x7e) ? c : ' ';
    };
    auto writeRightInt = [](char* dst, int width, unsigned val, bool neg) {
        char digits[12];
        int n = 0;
        do { digits[n++] = (char)('0' + (val % 10u)); val /= 10u; } while (val != 0u);
        if (neg) digits[n++] = '-';
        const int pad = width - n;
        for (int i = 0; i < pad; ++i) dst[i] = ' ';
        for (int i = 0; i < n; ++i) dst[pad + i] = digits[n - 1 - i];
    };
    if (raw.size() <= 5) {
        const size_t pad = 5 - raw.size();
        for (size_t i = 0; i < pad; ++i) out[i] = ' ';
        for (size_t i = 0; i < raw.size(); ++i) out[pad + i] = cleanChar(raw[i]);
        out[5] = '\0';
        return;
    }
    auto isWs = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    size_t b = 0, e = raw.size();
    while (b < e && isWs(raw[b])) ++b;
    while (e > b && isWs(raw[e - 1])) --e;
    const size_t tlen = e - b;
    if (tlen <= 5) {
        const bool trailingSpace = (e < raw.size() && raw[e] == ' ');
        if (trailingSpace && tlen <= 4) {
            const size_t pad = 4 - tlen;
            for (size_t i = 0; i < pad; ++i) out[i] = ' ';
            for (size_t i = 0; i < tlen; ++i) out[pad + i] = cleanChar(raw[b + i]);
            out[4] = ' ';
        } else {
            const size_t pad = 5 - tlen;
            for (size_t i = 0; i < pad; ++i) out[i] = ' ';
            for (size_t i = 0; i < tlen; ++i) out[pad + i] = cleanChar(raw[b + i]);
        }
        out[5] = '\0';
        return;
    }
    size_t p = b;
    bool neg = false;
    if (p < e && (raw[p] == '-' || raw[p] == '+')) { neg = (raw[p] == '-'); ++p; }
    const size_t digStart = p;
    while (p < e && raw[p] >= '0' && raw[p] <= '9') ++p;
    const size_t digEnd = p;
    const bool hasDigits = digEnd > digStart;
    const bool hasIcode = (digEnd + 1 == e) &&
                          (unsigned char)raw[digEnd] >= 0x20 && (unsigned char)raw[digEnd] <= 0x7e;
    if (hasDigits && (digEnd == e || hasIcode)) {
        const char ic = hasIcode ? raw[digEnd] : ' ';
        const unsigned mod = hasIcode ? (neg ? 1000u : 10000u) : (neg ? 10000u : 100000u);
        unsigned rem = 0;
        for (size_t i = digStart; i < digEnd; ++i)
            rem = (rem * 10u + (unsigned)(raw[i] - '0')) % mod;
        if (!neg) {
            if (!hasIcode && rem >= 10000u) writeRightInt(out, 5, rem, false);
            else { writeRightInt(out, 4, rem, false); out[4] = ic; }
        } else {
            if (rem == 0u) { writeRightInt(out, 4, 0u, false); out[4] = ic; }
            else if (!hasIcode && rem >= 1000u) writeRightInt(out, 5, rem, true);
            else { writeRightInt(out, 4, rem, true); out[4] = ic; }
        }
        out[5] = '\0';
        return;
    }
    for (size_t i = 0; i < 5; ++i) out[i] = cleanChar(raw[e - 5 + i]);
    out[5] = '\0';
}

// PDB text as OpenMM's PDBFile writes it (AlphaFold's relaxed output): one TER a chain, positions in A to 0.001
inline std::string writePdb(const Structure& s) {
    size_t nAtoms = 0;
    bool usedChain[256] = {};
    for (const auto& ch : s.chains) for (const Residue& R : ch) {
        nAtoms += R.atoms.size();
        if (R.chain.size() == 1) {
            const unsigned char uc = (unsigned char)R.chain[0];
            if (uc >= 0x20 && uc <= 0x7e) usedChain[uc] = true;
        }
    }
    static constexpr char PDB_CHAINS[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    static constexpr size_t PDB_CHAINS_N = sizeof(PDB_CHAINS) - 1;
    std::unordered_map<std::string, char> chainMap;
    size_t nextChainIdx = 0, fallbackChainIdx = 0;
    auto mapChain = [&](const std::string& raw) -> char {
        if (raw.empty()) return ' ';
        if (raw.size() == 1) {
            const unsigned char uc = (unsigned char)raw[0];
            if (uc >= 0x20 && uc <= 0x7e) return (char)uc;
        }
        auto it = chainMap.find(raw);
        if (it != chainMap.end()) return it->second;
        while (nextChainIdx < PDB_CHAINS_N && usedChain[(unsigned char)PDB_CHAINS[nextChainIdx]]) ++nextChainIdx;
        const char c = (nextChainIdx < PDB_CHAINS_N)
                           ? PDB_CHAINS[nextChainIdx++]
                           : PDB_CHAINS[fallbackChainIdx++ % PDB_CHAINS_N];
        usedChain[(unsigned char)c] = true;
        chainMap.emplace(raw, c);
        return c;
    };
    auto sanitizeChar = [](char c) -> char {
        const unsigned char uc = (unsigned char)c;
        return (uc >= 0x20 && uc <= 0x7e) ? c : ' ';
    };
    auto formatAtomName = [&](const Atom& a, char dst[5]) {
        for (int i = 0; i < 4; ++i) dst[i] = ' ';
        dst[4] = '\0';
        const bool leadSpace = a.name.size() < 4 && !a.name.empty() &&
                               std::isalpha((unsigned char)a.name[0]) && a.element.size() < 2;
        const size_t off = leadSpace ? 1 : 0;
        const size_t n = std::min<size_t>(a.name.size(), 4 - off);
        for (size_t k = 0; k < n; ++k) dst[off + k] = sanitizeChar(a.name[k]);
    };
    auto formatRightField = [&](const std::string& src, char* dst, size_t width) {
        const size_t n = std::min(src.size(), width);
        const size_t pad = width - n;
        for (size_t i = 0; i < pad; ++i) dst[i] = ' ';
        for (size_t i = 0; i < n; ++i) dst[pad + i] = sanitizeChar(src[i]);
        dst[width] = '\0';
    };
    auto formatCoord = [](double v, char dst[9]) {
        if (!std::isfinite(v)) fail("non-finite coordinate in writePdb");
        if (v <= -1000.0 || v >= 10000.0) fail("coordinate out of PDB range in writePdb");
        char tmp[32];
        const int len = snprintf(tmp, sizeof tmp, "%8.3f", v);
        if (len != 8) fail("coordinate out of PDB range in writePdb");
        for (int i = 0; i < 9; ++i) dst[i] = tmp[i];
    };
    std::string out;
    out.reserve(nAtoms * 82 + s.chains.size() * 40 + 8);
    char buf[128];
    int serial = 1;
    auto nextSerial = [&]() -> int {
        const int s0 = serial;
        if (++serial >= 100000) serial = 0;
        return s0;
    };
    for (const auto& ch : s.chains) {
        if (ch.empty()) continue;
        for (const Residue& R : ch) {
            const char chainCh = mapChain(R.chain);
            char resName[4], resId[6];
            formatRightField(R.name, resName, 3);
            formatPdbResId(R.id, resId);
            for (const Atom& a : R.atoms) {
                const double x = a.x[0] * 10, y = a.x[1] * 10, z = a.x[2] * 10;
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(a.bfactor))
                    fail("non-finite coordinate in writePdb");
                char xBuf[9], yBuf[9], zBuf[9], bfBuf[32], atomName[5], elemBuf[3];
                formatCoord(x, xBuf);
                formatCoord(y, yBuf);
                formatCoord(z, zBuf);
                const double bf = std::clamp(a.bfactor, -99.99, 999.99);
                const int bfLen = snprintf(bfBuf, sizeof bfBuf, "%6.2f", bf);
                if (bfLen != 6) fail("B-factor out of PDB range in writePdb");
                formatAtomName(a, atomName);
                formatRightField(a.element, elemBuf, 2);
                const int n = snprintf(buf, sizeof buf,
                                       "ATOM  %5d %-4.4s %3.3s %c%5.5s   %8.8s%8.8s%8.8s  1.00%6.6s          %2.2s  \n",
                                       nextSerial(), atomName, resName, chainCh, resId,
                                       xBuf, yBuf, zBuf, bfBuf, elemBuf);
                if (n > 0) out.append(buf, std::min<size_t>((size_t)n, sizeof(buf) - 1));
            }
        }
        const Residue& L = ch.back();
        const char terChain = mapChain(L.chain);
        char terResName[4], terResId[6];
        formatRightField(L.name, terResName, 3);
        formatPdbResId(L.id, terResId);
        const int n = snprintf(buf, sizeof buf, "TER   %5d      %3.3s %c%5.5s\n",
                               nextSerial(), terResName, terChain, terResId);
        if (n > 0) out.append(buf, std::min<size_t>((size_t)n, sizeof(buf) - 1));
    }
    out.append("END\n", 4);
    return out;
}

// ---- the tables
struct TermDef { char kind, next; std::vector<std::pair<int, std::string>> at; double p[3]; std::vector<int> nid; };   // nid: at's names interned (nameId)   // kind: B(ond) C(onstraint) A(ngle) T(orsion); next: '*' any, 'A' not a proline, 'P' a proline
struct AtomDef { std::string name, element, cls; double q, sig, eps, mass; int clsId = -1; int nameIdx = -1; };
struct VariantDef {
    std::vector<AtomDef> atoms; std::vector<TermDef> terms;
    std::vector<int> atomByNameId;
    int find(const std::string& n) const { for (size_t k = 0; k < atoms.size(); k++) if (atoms[k].name == n) return (int)k; return -1; }
    int findById(int id) const { return (id >= 0 && id < (int)atomByNameId.size()) ? atomByNameId[id] : -1; }
};
struct ImproperDef { std::string cls[4]; std::vector<int> per; std::vector<double> phase, k; int cid[4] = {-1, -1, -1, -1}; bool wild = false; };   // cls[0] the centre; "" a wildcard
struct HydrogenDef { std::string res, name, parent, variants, terminal; double maxph; };
struct Tables {
    std::map<std::string, VariantDef> var;               // "ALA M", "HID N", ...
    std::map<char, std::vector<TermDef>> ssbond;         // the terms between two disulfide-bonded CYX (sides 0 and 1)
    std::vector<HydrogenDef> hydrogens;
    std::vector<ImproperDef> impropers;           // amber99sb's, in its order
    std::map<std::string, std::vector<TermDef>> oxtSoft;   // PDBFixer's soft force field through a C-terminal residue's OXT
    std::vector<std::vector<int>> impsByCenter;   // per center clsId: matching improper indices in T.impropers order
    std::vector<int> wildCenterImps;              // impropers with wildcard center (cid[0] < 0)
};
// atom names as small integers (buildSystem's lookups)
inline int nameId(const std::string& n) {
    static std::shared_mutex mu;
    static std::unordered_map<std::string, int> ids;
    {
        std::shared_lock<std::shared_mutex> rlk(mu);
        auto it = ids.find(n);
        if (it != ids.end()) return it->second;
    }
    std::unique_lock<std::shared_mutex> wlk(mu);
    auto it = ids.find(n);
    if (it != ids.end()) return it->second;
    const int k = (int)ids.size();
    ids.emplace(n, k);
    return k;
}
inline int tableClsId(const std::string& c) {
    if (c.empty()) return -1;
    static std::shared_mutex mu;
    static std::unordered_map<std::string, int> ids;
    {
        std::shared_lock<std::shared_mutex> rlk(mu);
        auto it = ids.find(c);
        if (it != ids.end()) return it->second;
    }
    std::unique_lock<std::shared_mutex> wlk(mu);
    auto it = ids.find(c);
    if (it != ids.end()) return it->second;
    const int k = (int)ids.size();
    ids.emplace(c, k);
    return k;
}
inline const Tables& tables() {
    static const Tables T = [] {
    Tables T;
    auto skipWs = [](const char*& p, const char* end) {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
    };
    auto nextTok = [&](const char*& p, const char* end, const char*& tb, const char*& te) -> bool {
        skipWs(p, end);
        if (p >= end) return false;
        tb = p;
        while (p < end && *p != ' ' && *p != '\t' && *p != '\r') ++p;
        te = p;
        return true;
    };
    auto nextStr = [&](const char*& p, const char* end) -> std::string {
        const char *tb = nullptr, *te = nullptr;
        return nextTok(p, end, tb, te) ? std::string(tb, (size_t)(te - tb)) : std::string();
    };
    auto nextInt = [&](const char*& p, const char* end) -> int {
        skipWs(p, end);
        bool neg = false;
        if (p < end && (*p == '-' || *p == '+')) { neg = (*p == '-'); ++p; }
        int v = 0;
        while (p < end && *p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); ++p; }
        return neg ? -v : v;
    };
    auto nextDouble = [&](const char*& p, const char* end) -> double {
        skipWs(p, end);
        const char* start = p;
        // Fast locale-independent ASCII decimal/scientific parser; fallback to strtod for non-numeric (e.g. "inf")
        bool neg = false;
        if (p < end && (*p == '-' || *p == '+')) { neg = (*p == '-'); ++p; }
        unsigned long long mant = 0;
        int digits = 0, frac = 0;
        bool seenDot = false;
        const char* q = p;
        while (q < end) {
            const char c = *q;
            if (c >= '0' && c <= '9') {
                if (digits < 18) { mant = mant * 10 + (unsigned long long)(c - '0'); ++digits; if (seenDot) ++frac; }
                else if (!seenDot) { --frac; }
                ++q;
            } else if (c == '.' && !seenDot) {
                seenDot = true; ++q;
            } else break;
        }
        if (digits > 0 && digits <= 15) {
            int exp10 = -frac;
            if (q < end && (*q == 'e' || *q == 'E')) {
                const char* eq = q + 1;
                bool eneg = false;
                if (eq < end && (*eq == '-' || *eq == '+')) { eneg = (*eq == '-'); ++eq; }
                int ev = 0, ed = 0;
                while (eq < end && *eq >= '0' && *eq <= '9') { ev = ev * 10 + (*eq - '0'); ++eq; ++ed; }
                if (ed > 0) { exp10 += eneg ? -ev : ev; q = eq; }
            }
            if ((q == end || *q == ' ' || *q == '\t' || *q == '\r') && exp10 >= -22 && exp10 <= 22) {
                static constexpr double pow10[23] = {
                    1e0,1e1,1e2,1e3,1e4,1e5,1e6,1e7,1e8,1e9,1e10,1e11,1e12,1e13,1e14,1e15,1e16,1e17,1e18,1e19,1e20,1e21,1e22
                };
                p = q;
                double v = (double)mant;
                v = (exp10 >= 0) ? (v * pow10[exp10]) : (v / pow10[-exp10]);
                return neg ? -v : v;
            }
        }
        p = start;
        char* ep = nullptr;
        double v = std::strtod(p, &ep);
        if (ep > p) p = ep;
        return v;
    };
    auto parseTerm = [&](const char*& p, const char* end, char kind) {
        TermDef t; t.kind = kind;
        const char *tb = nullptr, *te = nullptr;
        t.next = nextTok(p, end, tb, te) ? *tb : '*';
        const int na = kind == 'A' ? 3 : (kind == 'T' || kind == 'I') ? 4 : 2;
        const int np = (kind == 'T' || kind == 'I') ? 3 : kind == 'C' ? 1 : 2;
        t.at.reserve((size_t)na); t.nid.reserve((size_t)na);
        for (int k = 0; k < na; k++) {
            const int o = nextInt(p, end);
            std::string n = nextStr(p, end);
            const int nid = nameId(n);
            t.at.push_back({o, std::move(n)});
            t.nid.push_back(nid);
        }
        t.p[0] = t.p[1] = t.p[2] = 0;
        for (int k = 0; k < np; k++) t.p[k] = nextDouble(p, end);
        return t;
    };
    auto tokEq = [](const char* tb, const char* te, const char* lit) -> bool {
        size_t i = 0;
        while (lit[i] && tb + i < te) { if (tb[i] != lit[i]) return false; ++i; }
        return lit[i] == '\0' && tb + i == te;
    };
    const char* curLine = AMBER99SB_TABLE;
    VariantDef* cur = nullptr;
    std::vector<TermDef>* curTerms = nullptr;
    while (*curLine) {
        const char* eol = curLine;
        while (*eol && *eol != '\n') ++eol;
        const char* p = curLine;
        curLine = (*eol == '\n') ? eol + 1 : eol;
        const char *tb = nullptr, *te = nullptr;
        if (!nextTok(p, eol, tb, te)) continue;
        const size_t tlen = (size_t)(te - tb);
        if (tlen == 1 && *tb == 'A') {
            AtomDef a;
            a.name = nextStr(p, eol); a.element = nextStr(p, eol); a.cls = nextStr(p, eol);
            a.q = nextDouble(p, eol); a.sig = nextDouble(p, eol); a.eps = nextDouble(p, eol); a.mass = nextDouble(p, eol);
            a.nameIdx = nameId(a.name);
            a.clsId = tableClsId(a.cls);
            cur->atoms.push_back(std::move(a));
        } else if (tlen == 1 && *tb == 'H') {
            HydrogenDef h;
            h.res = nextStr(p, eol); h.name = nextStr(p, eol); h.parent = nextStr(p, eol);
            const std::string mp = nextStr(p, eol);
            h.variants = nextStr(p, eol); h.terminal = nextStr(p, eol);
            h.maxph = std::strtod(mp.c_str(), nullptr);   // (maxph may be "inf")
            T.hydrogens.push_back(std::move(h));
        } else if (tokEq(tb, te, "BOND")) curTerms->push_back(parseTerm(p, eol, 'B'));
        else if (tokEq(tb, te, "CONS")) curTerms->push_back(parseTerm(p, eol, 'C'));
        else if (tokEq(tb, te, "ANGLE")) curTerms->push_back(parseTerm(p, eol, 'A'));
        else if (tokEq(tb, te, "TORS")) curTerms->push_back(parseTerm(p, eol, 'T'));
        else if (tokEq(tb, te, "IMPR")) curTerms->push_back(parseTerm(p, eol, 'I'));
        else if (tokEq(tb, te, "VAR")) {
            std::string n = nextStr(p, eol), st = nextStr(p, eol);
            cur = &T.var[n + " " + st]; curTerms = &cur->terms;
        } else if (tokEq(tb, te, "SSBOND")) {
            std::string st = nextStr(p, eol);
            curTerms = &T.ssbond[st[0]]; cur = nullptr;
        } else if (tokEq(tb, te, "IMPDEF")) {
            ImproperDef d;
            for (int k = 0; k < 4; k++) {
                d.cls[k] = nextStr(p, eol);
                if (d.cls[k] == "*") d.cls[k].clear();
                d.cid[k] = tableClsId(d.cls[k]);
            }
            d.wild = d.cid[0] < 0 || d.cid[1] < 0 || d.cid[2] < 0 || d.cid[3] < 0;
            const int nt = nextInt(p, eol);
            d.per.reserve((size_t)nt); d.phase.reserve((size_t)nt); d.k.reserve((size_t)nt);
            for (int k = 0; k < nt; k++) {
                const double a = nextDouble(p, eol), b = nextDouble(p, eol), c = nextDouble(p, eol);
                d.per.push_back((int)a); d.phase.push_back(b); d.k.push_back(c);
            }
            T.impropers.push_back(std::move(d));
        } else if (tokEq(tb, te, "OXTSOFT")) {
            std::string rn = nextStr(p, eol), k = nextStr(p, eol);
            T.oxtSoft[rn].push_back(parseTerm(p, eol, k == "BOND" ? 'B' : k == "ANGLE" ? 'A' : k == "IMPR" ? 'I' : 'T'));
        }
    }
    int maxCls = -1;
    for (auto& kv : T.var) {
        auto& v = kv.second;
        int maxId = -1;
        for (const auto& a : v.atoms) {
            if (a.nameIdx > maxId) maxId = a.nameIdx;
            if (a.clsId > maxCls) maxCls = a.clsId;
        }
        v.atomByNameId.assign((size_t)(maxId + 1), -1);
        for (int k = 0; k < (int)v.atoms.size(); k++) v.atomByNameId[v.atoms[k].nameIdx] = k;
    }
    for (const auto& d : T.impropers) for (int k = 0; k < 4; k++) if (d.cid[k] > maxCls) maxCls = d.cid[k];
    T.impsByCenter.assign((size_t)(maxCls + 1), {});
    for (int idx = 0; idx < (int)T.impropers.size(); idx++) {
        const int c0 = T.impropers[idx].cid[0];
        if (c0 < 0) {
            T.wildCenterImps.push_back(idx);
            for (auto& bucket : T.impsByCenter) bucket.push_back(idx);
        } else {
            T.impsByCenter[c0].push_back(idx);
        }
    }
    return T;
    }();
    return T;
}

// ---- a System: amber99sb on a structure that has every atom its templates want (heavy atoms, OXT, hydrogens)
struct Bond { int i, j; double r0, k; };
struct Constraint { int i, j; double d; };
struct Angle { int i, j, l; double th0, k; };
struct Torsion { int i, j, l, m; int per; double phase, k; };
struct Exception { int i, j; double qq, sig, eps; };
struct System {
    int n = 0;
    std::vector<double> x;                                       // positions, nm (3n)
    std::vector<double> q, sig, eps, mass; std::vector<char> heavy; std::vector<std::string> element, cls;
    std::vector<int> resOf; std::vector<std::string> names;      // each atom's residue (flat index) and name
    std::vector<Bond> bonds; std::vector<Constraint> cons; std::vector<Angle> angles; std::vector<Torsion> torsions;
    std::vector<Exception> exceptions;                           // every 1-2 and 1-3 pair (qq = eps = 0) and 1-4 pair (scaled)
    std::vector<std::string> variant;                            // per residue ("HIE", "CYX", ...)
};

// a residue's variant from the hydrogens it has, as amber99sb's templates tell them apart
inline std::string variantOf(const Residue& r) {
    auto has = [&](const char* n) { return r.find(n) >= 0; };
    if (r.name == "HIS") return has("HD1") && has("HE2") ? "HIP" : has("HD1") ? "HID" : "HIE";
    if (r.name == "CYS") return has("HG") ? "CYS" : "CYX";
    if (r.name == "ASP") return has("HD2") ? "ASH" : "ASP";
    if (r.name == "GLU") return has("HE2") ? "GLH" : "GLU";
    if (r.name == "LYS") return has("HZ3") ? "LYS" : "LYN";
    return r.name;
}

// Topology.createDisulfideBonds on n sulfurs at at(k): each in turn to the nearest earlier one still free, within 0.3 nm
template <class At> std::vector<std::pair<int, int>> disulfidePairs(int n, At at) {
    // Use cleanProtein's 0.001 A PDB grid on both sides of the round trip. The bounded
    // integer differences and their squared sum are exact in double, including at 3.000 A.
    constexpr double cutoff = 3000.0;
    auto distance2 = [&](int a, int b) {
        double d2 = 0;
        for (int m = 0; m < 3; m++) {
            const double d = std::round(at(a)[m] * 1e4) - std::round(at(b)[m] * 1e4);
            if (!std::isfinite(d) || std::fabs(d) >= cutoff) return cutoff * cutoff;
            d2 += d * d;
        }
        return d2;
    };
    std::vector<std::pair<int, int>> out; std::vector<char> taken(n, 0);
    for (int b = 0; b < n; b++) {
        int best = -1; double least = cutoff * cutoff;
        for (int a = 0; a < b; a++) {
            if (taken[a]) continue;
            const double d2 = distance2(a, b);
            if (d2 < least) { least = d2; best = a; }
        }
        if (best >= 0) { taken[best] = taken[b] = 1; out.push_back({best, b}); }
    }
    return out;
}

inline System buildSystem(const Structure& s) {
    const Tables& T = tables(); System S;
    size_t totalRes = 0, totalAtoms = 0;
    for (const auto& ch : s.chains) { totalRes += ch.size(); for (const auto& R : ch) totalAtoms += R.atoms.size(); }
    S.x.reserve(totalAtoms * 3);
    S.q.reserve(totalAtoms); S.sig.reserve(totalAtoms); S.eps.reserve(totalAtoms); S.mass.reserve(totalAtoms);
    S.heavy.reserve(totalAtoms); S.element.reserve(totalAtoms); S.cls.reserve(totalAtoms);
    S.resOf.reserve(totalAtoms); S.names.reserve(totalAtoms);
    std::vector<const VariantDef*> vdef; vdef.reserve(totalRes);
    std::vector<int> resBase; resBase.reserve(totalRes);
    std::vector<std::pair<int, int>> resPos; resPos.reserve(totalRes);   // (chain, index)
    S.variant.reserve(totalRes);
    std::vector<int> acls; acls.reserve(totalAtoms);
    // atom lookup: (flat residue, name id), through each residue's table of its atoms by name id
    std::vector<std::vector<int>> lut; lut.reserve(totalRes);
    std::vector<char> seenBuf;
    for (size_t c = 0; c < s.chains.size(); c++) {
        for (size_t r = 0; r < s.chains[c].size(); r++) {
            const Residue& R = s.chains[c][r];
            const std::string v = variantOf(R);
            const char st = r == 0 ? 'N' : (r + 1 == s.chains[c].size() ? 'C' : 'M');
            auto it = T.var.find(v + " " + st);
            if (it == T.var.end()) fail("no amber99sb template for " + v + " (" + std::string(1, st) + ") at residue " + R.id + " chain " + R.chain);
            const VariantDef& D = it->second;
            if (D.atoms.size() != R.atoms.size()) fail("residue " + R.name + " " + R.id + " has " + std::to_string(R.atoms.size()) + " atoms, its template " + std::to_string(D.atoms.size()));
            const int base = S.n;
            const int resIdx = (int)resBase.size();
            resBase.push_back(base); vdef.push_back(&D); resPos.push_back({(int)c, (int)r}); S.variant.push_back(v);
            seenBuf.assign(D.atoms.size(), 0);
            lut.emplace_back();
            auto& L = lut.back();
            for (int ai = 0; ai < (int)R.atoms.size(); ai++) {
                const Atom& a = R.atoms[ai];
                const int nid = nameId(a.name);
                const int k = D.findById(nid);
                if (k < 0) fail("atom " + a.name + " of " + R.name + " " + R.id + " is not in its template");
                if (seenBuf[k]) fail("duplicate atom " + a.name + " in residue " + R.name + " " + R.id);
                seenBuf[k] = 1;
                if (nid >= (int)L.size()) L.resize((size_t)(nid + 1), -1);
                if (L[nid] < 0) L[nid] = base + ai;
                const AtomDef& d = D.atoms[k];
                S.x.push_back(a.x[0]); S.x.push_back(a.x[1]); S.x.push_back(a.x[2]);
                S.q.push_back(d.q); S.sig.push_back(d.sig); S.eps.push_back(d.eps); S.mass.push_back(d.mass);
                S.heavy.push_back(d.element != "H"); S.element.push_back(d.element); S.cls.push_back(d.cls);
                acls.push_back(d.clsId);
                S.resOf.push_back(resIdx); S.names.push_back(a.name); S.n++;
            }
        }
    }
    auto atomAt = [&](int res, int id) { return id < (int)lut[res].size() ? lut[res][id] : -1; };
    auto neighbour = [&](int res, int off) {            // the flat index of the residue off along its chain, or -1
        const auto [c, r] = resPos[res]; const int t = r + off;
        if (t < 0 || t >= (int)s.chains[c].size()) return -1;
        return res + off;
    };
    std::vector<std::pair<int, int>> graph; graph.reserve((size_t)S.n * 2);
    S.bonds.reserve((size_t)S.n); S.cons.reserve((size_t)S.n); S.angles.reserve((size_t)S.n * 2); S.torsions.reserve((size_t)S.n * 3);
    auto instantiate = [&](const TermDef& t, auto resolve) {
        int ix[4]; for (size_t k = 0; k < t.at.size(); k++) { const int a = resolve(t.at[k].first, t.nid[k]); if (a < 0) return; ix[k] = a; }
        if (t.kind == 'B') { S.bonds.push_back({ix[0], ix[1], t.p[0], t.p[1]}); graph.push_back({ix[0], ix[1]}); }
        else if (t.kind == 'C') { S.cons.push_back({ix[0], ix[1], t.p[0]}); graph.push_back({ix[0], ix[1]}); }
        else if (t.kind == 'A') S.angles.push_back({ix[0], ix[1], ix[2], t.p[0], t.p[1]});
        else {
            // an improper (a1, a2, centre, a4): OpenMM orders a1 and a2 by atom index when they are the same element
            if (t.kind == 'I' && S.element[ix[0]] == S.element[ix[1]] && ix[0] > ix[1]) std::swap(ix[0], ix[1]);
            S.torsions.push_back({ix[0], ix[1], ix[2], ix[3], (int)t.p[0], t.p[1], t.p[2]});
        }
    };
    for (int res = 0; res < (int)vdef.size(); res++) {
        const int nx = neighbour(res, 1); const bool nextPro = nx >= 0 && S.variant[nx] == "PRO";
        for (const TermDef& t : vdef[res]->terms) {
            if ((t.next == 'A' && nextPro) || (t.next == 'P' && !nextPro)) continue;
            instantiate(t, [&](int o, int id) { const int r2 = neighbour(res, o); return r2 < 0 ? -1 : atomAt(r2, id); });
        }
    }
    // disulfides: CYX pairs with SG within 0.3 nm (OpenMM's Topology.createDisulfideBonds)
    std::vector<int> cyx; for (int res = 0; res < (int)vdef.size(); res++) if (S.variant[res] == "CYX") cyx.push_back(res);
    std::vector<char> paired(vdef.size(), 0);
    const int sgId = nameId("SG");
    for (const auto& p : disulfidePairs((int)cyx.size(), [&](int k) { return &S.x[3 * atomAt(cyx[k], sgId)]; })) {
        paired[cyx[p.first]] = paired[cyx[p.second]] = 1;
        for (const TermDef& t : T.ssbond.at('M')) instantiate(t, [&](int side, int id) { return atomAt(cyx[side == 0 ? p.first : p.second], id); });
    }
    for (int res : cyx) if (!paired[res]) fail("a CYS without its hydrogen and no disulfide partner (residue " + std::to_string(res) + ")");
    // the exceptions, from the bond graph as NonbondedForce.createExceptionsFromBonds: 1-2 and 1-3 excluded, 1-4 scaled
    std::vector<std::vector<int>> nb(S.n);
    for (auto [i, j] : graph) { nb[i].push_back(j); nb[j].push_back(i); }
    for (auto& v : nb) { std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end()); }
    // the impropers, as OpenMM's ForceField makes them (_matchImproper, "default" ordering): every atom with three or
    // more bonded atoms, every three of them in index order; the first permutation of the three matching a definition's
    // classes (a later definition without wildcards overriding one with), written (a1, a2, centre, a4) with a1 and a2
    // swapped by index when they are one element, else when a1 is not a carbon and a2 is (or is heavier)
    for (int c = 0; c < S.n; c++) {
        const auto& b = nb[c]; if (b.size() < 3) continue;
        const int cc = acls[c];
        const auto& cands = (cc >= 0 && cc < (int)T.impsByCenter.size()) ? T.impsByCenter[cc] : T.wildCenterImps;
        if (cands.empty()) continue;
        for (size_t x = 0; x < b.size(); x++) for (size_t y = x + 1; y < b.size(); y++) for (size_t z = y + 1; z < b.size(); z++) {
            const int tor[4] = {c, b[x], b[y], b[z]};
            const ImproperDef* md = nullptr; int ma[4] = {0, 0, 0, 0};
            auto isC = [&](int a, int want) { return want < 0 || acls[a] == want; };
            for (const int idx : cands) {
                const ImproperDef& d = T.impropers[idx];
                if (md && d.wild) continue;
                const int* cl = d.cid;
                static const int perm[6][3] = {{1, 2, 3}, {1, 3, 2}, {2, 1, 3}, {2, 3, 1}, {3, 1, 2}, {3, 2, 1}};
                for (const auto& p : perm) {
                    if (!isC(tor[p[0]], cl[1]) || !isC(tor[p[1]], cl[2]) || !isC(tor[p[2]], cl[3])) continue;
                    int a1 = tor[p[0]], a2 = tor[p[1]];
                    const std::string &e1 = S.element[a1], &e2 = S.element[a2];
                    if (e1 == e2 && a1 > a2) std::swap(a1, a2);
                    else if (e1 != "C" && (e2 == "C" || S.mass[a1] < S.mass[a2])) std::swap(a1, a2);
                    ma[0] = a1; ma[1] = a2; ma[2] = tor[0]; ma[3] = tor[p[2]]; md = &d;
                    break;
                }
            }
            if (md) for (size_t k = 0; k < md->k.size(); k++) if (md->k[k] != 0) S.torsions.push_back({ma[0], ma[1], ma[2], ma[3], md->per[k], md->phase[k], md->k[k]});
        }
    }
    S.exceptions.reserve((size_t)S.n * 6);
    std::vector<unsigned char> minD((size_t)S.n, 0);
    std::vector<int> touched;
    touched.reserve(32);
    for (int i = 0; i < S.n; i++) {
        touched.clear();
        for (int j : nb[i]) {
            if (j > i) {
                if (!minD[j]) { touched.push_back(j); minD[j] = 1; }
                else if (minD[j] > 1) minD[j] = 1;
            }
            for (int l : nb[j]) if (l != i) {
                if (l > i) {
                    if (!minD[l]) { touched.push_back(l); minD[l] = 2; }
                    else if (minD[l] > 2) minD[l] = 2;
                }
                for (int m : nb[l]) if (m != j && m > i) {
                    if (!minD[m]) { touched.push_back(m); minD[m] = 3; }
                }
            }
        }
        std::sort(touched.begin(), touched.end());
        for (int j : touched) {
            const unsigned char d = minD[j];
            minD[j] = 0;
            if (d < 3) S.exceptions.push_back({i, j, 0, 1, 0});
            else S.exceptions.push_back({i, j, 0.833333 * S.q[i] * S.q[j], 0.5 * (S.sig[i] + S.sig[j]), 0.5 * std::sqrt(S.eps[i] * S.eps[j])});
        }
    }
    return S;
}

// a periodic torsion k (1 + cos(n phi - phase)) on atoms i j l m: its energy, its forces added to f (GROMACS's
// formulation: phi the IUPAC dihedral)
inline double torsionTerm(const double* x, int i, int j, int l, int m, int per, double phase, double k, double* f) {
    auto cross = [](const double* a, const double* b, double* o) { o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0]; };
    auto dot = [](const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    double rij[3], rkj[3], rkl[3]; for (int q = 0; q < 3; q++) { rij[q] = x[3 * i + q] - x[3 * j + q]; rkj[q] = x[3 * l + q] - x[3 * j + q]; rkl[q] = x[3 * l + q] - x[3 * m + q]; }
    double mv[3], nv[3]; cross(rij, rkj, mv); cross(rkj, rkl, nv);
    const double m2 = dot(mv, mv), n2 = dot(nv, nv), rkj2 = dot(rkj, rkj), rkjn = std::sqrt(rkj2);
    const double mn = std::sqrt(m2 * n2);
    if (!std::isfinite(m2) || !std::isfinite(n2) || !std::isfinite(rkj2) || !std::isfinite(mn)) return NAN;
    if (m2 == 0.0 || n2 == 0.0 || rkj2 == 0.0 || mn == 0.0) return 0.0;
    double c = dot(mv, nv) / mn; c = std::max(-1.0, std::min(1.0, c));
    const double phi = (dot(rij, nv) < 0 ? -1.0 : 1.0) * std::acos(c);
    const double E = k * (1 + std::cos(per * phi - phase)), dV = -k * per * std::sin(per * phi - phase);
    const double p_ = dot(rij, rkj) / (rkjn * rkjn), q_ = dot(rkl, rkj) / (rkjn * rkjn);
    for (int q = 0; q < 3; q++) {
        const double fi = -dV * rkjn / m2 * mv[q], fl = dV * rkjn / n2 * nv[q];
        f[3 * i + q] += fi; f[3 * m + q] += fl; f[3 * j + q] += -fi + p_ * fi - q_ * fl; f[3 * l + q] += -fl - p_ * fi + q_ * fl;
    }
    return E;
}
// a harmonic angle 0.5 k (theta - th0)^2 on i j l
inline double angleTerm(const double* x, int i, int j, int l, double th0, double k, double* f) {
    double u[3], v[3]; for (int q = 0; q < 3; q++) { u[q] = x[3 * i + q] - x[3 * j + q]; v[q] = x[3 * l + q] - x[3 * j + q]; }
    const double ru2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2], rv2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    const double ru = std::sqrt(ru2), rv = std::sqrt(rv2), rurv = ru * rv;
    if (!std::isfinite(ru2) || !std::isfinite(rv2) || !std::isfinite(rurv)) return NAN;
    if (ru2 == 0.0 || rv2 == 0.0 || rurv == 0.0) return 0.0;
    double c = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / rurv; c = std::max(-1.0, std::min(1.0, c));
    const double dth = std::acos(c) - th0, s = std::max(1e-12, std::sqrt(1 - c * c)), g = -k * dth / s;
    for (int q = 0; q < 3; q++) {
        const double dci = (v[q] / (ru * rv) - c * u[q] / (ru * ru)), dcl = (u[q] / (ru * rv) - c * v[q] / (rv * rv));
        f[3 * i + q] -= g * dci; f[3 * l + q] -= g * dcl; f[3 * j + q] += g * (dci + dcl);
    }
    return 0.5 * k * dth * dth;
}

// ---- energies (kJ/mol) and forces (kJ/mol/nm) on the host, in double: bonds, angles, torsions, nonbonded (all pairs, no
// cutoff, the exceptions in place of their pairs), and the restraints (k to x0 on the atoms with restrain[i])
struct Energies { double bond = 0, angle = 0, torsion = 0, nonbonded = 0, restraint = 0; double total() const { return bond + angle + torsion + nonbonded + restraint; } };
constexpr double ONE_4PI_EPS0 = 138.935456;

namespace detail {
#if defined(__GNUC__) || defined(__clang__)
#define OMM_RELAX_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define OMM_RELAX_RESTRICT __restrict
#else
#define OMM_RELAX_RESTRICT
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__FMA__) && (!defined(__APPLE__) || defined(OMM_RELAX_FORCE_RUNTIME_DISPATCH))
#define OMM_RELAX_X86_DYN 1
inline int x86SimdLevel() {
    static const int lvl = __builtin_cpu_supports("avx512f") ? 2 : (__builtin_cpu_supports("avx2") ? 1 : 0);
    return lvl;
}
#else
#define OMM_RELAX_X86_DYN 0
inline int x86SimdLevel() { return 0; }
#endif

inline void evalNbPairScalar(
    double xi, double yi, double zi, double qsi, double hsi, double sei, int j,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qv, const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz,
    double& fxi, double& fyi, double& fzi, double& ei) {
    const double dx = xi - px[j], dy = yi - py[j], dz = zi - pz[j];
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (!std::isfinite(r2)) { ei = NAN; return; }
    if (r2 == 0.0) { if (!std::isnan(ei)) ei = INFINITY; return; }
    const double ir2 = 1.0 / r2, ir = std::sqrt(ir2);
    const double sg = hsi + hs[j], ep = sei * se[j];
    const double sr2 = sg * sg * ir2, s6 = sr2 * sr2 * sr2, s12 = s6 * s6;
    const double coul = qsi * qv[j] * ir;
    ei += coul + 4.0 * ep * (s12 - s6);
    const double g = (coul + 24.0 * ep * (2.0 * s12 - s6)) * ir2;
    const double gx = g * dx, gy = g * dy, gz = g * dz;
    fxi += gx; fyi += gy; fzi += gz;
    fx[j] -= gx; fy[j] -= gy; fz[j] -= gz;
}

#if defined(__AVX2__) || defined(__SSE2__)
#if !defined(__FMA__) && defined(__GNUC__) && !defined(__clang__)
#define OMM_RELAX_NO_FMA_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define OMM_RELAX_NO_FMA_CONTRACT
#endif
#define OMM_RELAX_AVX512_TARGET __attribute__((target("avx512f"))) OMM_RELAX_NO_FMA_CONTRACT
#define OMM_RELAX_DYN_AVX2_TARGET __attribute__((target("avx2"))) OMM_RELAX_NO_FMA_CONTRACT
#if defined(__AVX2__)
using NbAccVec = __m256d;
inline NbAccVec nbZeroAcc() { return _mm256_setzero_pd(); }
inline double nbHsumAcc(NbAccVec v) { double b[4]; _mm256_storeu_pd(b, v); return (b[0] + b[1]) + (b[2] + b[3]); }
#define OMM_RELAX_AVX2_TARGET
#define OMM_RELAX_FOLD256(acc, v) _mm256_add_pd((acc), (v))
#define OMM_RELAX_FOLD512(acc, v) _mm256_add_pd(_mm256_add_pd((acc), _mm512_castpd512_pd256(v)), _mm512_extractf64x4_pd((v), 1))
#else
using NbAccVec = __m128d;
inline NbAccVec nbZeroAcc() { return _mm_setzero_pd(); }
inline double nbHsumAcc(NbAccVec v) { double b[2]; _mm_storeu_pd(b, v); return b[0] + b[1]; }
#define OMM_RELAX_AVX2_TARGET OMM_RELAX_DYN_AVX2_TARGET
#define OMM_RELAX_FOLD256(acc, v) _mm_add_pd(_mm_add_pd((acc), _mm256_castpd256_pd128(v)), _mm256_extractf128_pd((v), 1))
#define OMM_RELAX_FOLD512(acc, v) _mm_add_pd(_mm_add_pd(_mm_add_pd(_mm_add_pd((acc), \
    _mm256_castpd256_pd128(_mm512_castpd512_pd256(v))), _mm256_extractf128_pd(_mm512_castpd512_pd256(v), 1)), \
    _mm256_castpd256_pd128(_mm512_extractf64x4_pd((v), 1))), _mm256_extractf128_pd(_mm512_extractf64x4_pd((v), 1), 1))
#endif

struct NbSegAcc { NbAccVec vfxi, vfyi, vfzi, vei; double fxi, fyi, fzi, ei; };
struct NbRowAcc {
    NbAccVec vfx0, vfy0, vfz0, ve0, vfx1, vfy1, vfz1, ve1;
    double fx0, fy0, fz0, e0, fx1, fy1, fz1, e1;
    int i0, i1, split, curJ;
};
inline void initRowAcc(NbRowAcc& r, int i0, int i1, int split,
                       double fx0, double fy0, double fz0, double e0,
                       double fx1, double fy1, double fz1, double e1) {
    r.vfx0 = r.vfy0 = r.vfz0 = r.ve0 = nbZeroAcc();
    r.vfx1 = r.vfy1 = r.vfz1 = r.ve1 = nbZeroAcc();
    r.fx0 = fx0; r.fy0 = fy0; r.fz0 = fz0; r.e0 = e0;
    r.fx1 = fx1; r.fy1 = fy1; r.fz1 = fz1; r.e1 = e1;
    r.i0 = i0; r.i1 = i1; r.split = split; r.curJ = split;
}

#if !defined(__AVX2__)
inline void stepSegSse2One(
    double xi, double yi, double zi, double qsi, double hsi, double sei, int j,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qv, const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz, NbSegAcc& a) {
    const __m128d dx = _mm_sub_pd(_mm_set1_pd(xi), _mm_loadu_pd(px + j));
    const __m128d dy = _mm_sub_pd(_mm_set1_pd(yi), _mm_loadu_pd(py + j));
    const __m128d dz = _mm_sub_pd(_mm_set1_pd(zi), _mm_loadu_pd(pz + j));
    const __m128d r2 = _mm_add_pd(_mm_add_pd(_mm_mul_pd(dx, dx), _mm_mul_pd(dy, dy)), _mm_mul_pd(dz, dz));
    const __m128d ok = _mm_and_pd(_mm_cmpgt_pd(r2, _mm_setzero_pd()), _mm_cmplt_pd(r2, _mm_set1_pd(INFINITY)));
    if (_mm_movemask_pd(ok) != 0x3) {
        for (int k = 0; k < 2; k++) evalNbPairScalar(xi, yi, zi, qsi, hsi, sei, j + k, px, py, pz, qv, hs, se, fx, fy, fz, a.fxi, a.fyi, a.fzi, a.ei);
        return;
    }
    const __m128d ir2 = _mm_div_pd(_mm_set1_pd(1.0), r2), ir = _mm_sqrt_pd(ir2);
    const __m128d sg = _mm_add_pd(_mm_set1_pd(hsi), _mm_loadu_pd(hs + j));
    const __m128d ep = _mm_mul_pd(_mm_set1_pd(sei), _mm_loadu_pd(se + j));
    const __m128d sr2 = _mm_mul_pd(_mm_mul_pd(sg, sg), ir2);
    const __m128d s6 = _mm_mul_pd(_mm_mul_pd(sr2, sr2), sr2), s12 = _mm_mul_pd(s6, s6);
    const __m128d coul = _mm_mul_pd(_mm_mul_pd(_mm_set1_pd(qsi), _mm_loadu_pd(qv + j)), ir);
    a.vei = _mm_add_pd(a.vei, _mm_add_pd(coul, _mm_mul_pd(_mm_mul_pd(_mm_set1_pd(4.0), ep), _mm_sub_pd(s12, s6))));
    const __m128d g = _mm_mul_pd(_mm_add_pd(coul, _mm_mul_pd(_mm_mul_pd(_mm_set1_pd(24.0), ep), _mm_sub_pd(_mm_mul_pd(_mm_set1_pd(2.0), s12), s6))), ir2);
    const __m128d gx = _mm_mul_pd(g, dx), gy = _mm_mul_pd(g, dy), gz = _mm_mul_pd(g, dz);
    a.vfxi = _mm_add_pd(a.vfxi, gx); a.vfyi = _mm_add_pd(a.vfyi, gy); a.vfzi = _mm_add_pd(a.vfzi, gz);
    _mm_storeu_pd(fx + j, _mm_sub_pd(_mm_loadu_pd(fx + j), gx));
    _mm_storeu_pd(fy + j, _mm_sub_pd(_mm_loadu_pd(fy + j), gy));
    _mm_storeu_pd(fz + j, _mm_sub_pd(_mm_loadu_pd(fz + j), gz));
}
inline void stepTail2Sse2Loop(
    NbRowAcc& r, int limit,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qs, const double* OMM_RELAX_RESTRICT qv,
    const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz) {
    const double x0 = px[r.i0], y0 = py[r.i0], z0 = pz[r.i0], qs0 = qs[r.i0], hs0 = hs[r.i0], se0 = se[r.i0];
    const double x1 = px[r.i1], y1 = py[r.i1], z1 = pz[r.i1], qs1 = qs[r.i1], hs1 = hs[r.i1], se1 = se[r.i1];
    __m128d vfx0 = r.vfx0, vfy0 = r.vfy0, vfz0 = r.vfz0, ve0 = r.ve0;
    __m128d vfx1 = r.vfx1, vfy1 = r.vfy1, vfz1 = r.vfz1, ve1 = r.ve1;
    double fx0 = r.fx0, fy0 = r.fy0, fz0 = r.fz0, e0 = r.e0;
    double fx1 = r.fx1, fy1 = r.fy1, fz1 = r.fz1, e1 = r.e1;
    int j = r.curJ;
    for (; j + 1 < limit; j += 2) {
        const __m128d xj = _mm_loadu_pd(px + j), yj = _mm_loadu_pd(py + j), zj = _mm_loadu_pd(pz + j);
        const __m128d dx0 = _mm_sub_pd(_mm_set1_pd(x0), xj), dy0 = _mm_sub_pd(_mm_set1_pd(y0), yj), dz0 = _mm_sub_pd(_mm_set1_pd(z0), zj);
        const __m128d r2_0 = _mm_add_pd(_mm_add_pd(_mm_mul_pd(dx0, dx0), _mm_mul_pd(dy0, dy0)), _mm_mul_pd(dz0, dz0));
        const __m128d dx1 = _mm_sub_pd(_mm_set1_pd(x1), xj), dy1 = _mm_sub_pd(_mm_set1_pd(y1), yj), dz1 = _mm_sub_pd(_mm_set1_pd(z1), zj);
        const __m128d r2_1 = _mm_add_pd(_mm_add_pd(_mm_mul_pd(dx1, dx1), _mm_mul_pd(dy1, dy1)), _mm_mul_pd(dz1, dz1));
        const __m128d vzero = _mm_setzero_pd(), vinf = _mm_set1_pd(INFINITY);
        const __m128d ok0 = _mm_and_pd(_mm_cmpgt_pd(r2_0, vzero), _mm_cmplt_pd(r2_0, vinf));
        const __m128d ok1 = _mm_and_pd(_mm_cmpgt_pd(r2_1, vzero), _mm_cmplt_pd(r2_1, vinf));
        if (_mm_movemask_pd(_mm_and_pd(ok0, ok1)) != 0x3) {
            for (int k = 0; k < 2; k++) {
                evalNbPairScalar(x0, y0, z0, qs0, hs0, se0, j + k, px, py, pz, qv, hs, se, fx, fy, fz, fx0, fy0, fz0, e0);
                evalNbPairScalar(x1, y1, z1, qs1, hs1, se1, j + k, px, py, pz, qv, hs, se, fx, fy, fz, fx1, fy1, fz1, e1);
            }
            continue;
        }
        const __m128d qj = _mm_loadu_pd(qv + j), hsj = _mm_loadu_pd(hs + j), sej = _mm_loadu_pd(se + j);
        const __m128d vone = _mm_set1_pd(1.0), v4 = _mm_set1_pd(4.0), v24 = _mm_set1_pd(24.0);
        const __m128d ir2_0 = _mm_div_pd(vone, r2_0), ir_0 = _mm_sqrt_pd(ir2_0);
        const __m128d sg0 = _mm_add_pd(_mm_set1_pd(hs0), hsj), ep0 = _mm_mul_pd(_mm_set1_pd(se0), sej);
        const __m128d sr2_0 = _mm_mul_pd(_mm_mul_pd(sg0, sg0), ir2_0);
        const __m128d s6_0 = _mm_mul_pd(_mm_mul_pd(sr2_0, sr2_0), sr2_0), s12_0 = _mm_mul_pd(s6_0, s6_0);
        const __m128d c0 = _mm_mul_pd(_mm_mul_pd(_mm_set1_pd(qs0), qj), ir_0);
        ve0 = _mm_add_pd(ve0, _mm_add_pd(c0, _mm_mul_pd(_mm_mul_pd(v4, ep0), _mm_sub_pd(s12_0, s6_0))));
        const __m128d g0 = _mm_mul_pd(_mm_add_pd(c0, _mm_mul_pd(_mm_mul_pd(v24, ep0), _mm_sub_pd(_mm_mul_pd(_mm_set1_pd(2.0), s12_0), s6_0))), ir2_0);
        const __m128d gx0 = _mm_mul_pd(g0, dx0), gy0 = _mm_mul_pd(g0, dy0), gz0 = _mm_mul_pd(g0, dz0);
        vfx0 = _mm_add_pd(vfx0, gx0); vfy0 = _mm_add_pd(vfy0, gy0); vfz0 = _mm_add_pd(vfz0, gz0);

        const __m128d ir2_1 = _mm_div_pd(vone, r2_1), ir_1 = _mm_sqrt_pd(ir2_1);
        const __m128d sg1 = _mm_add_pd(_mm_set1_pd(hs1), hsj), ep1 = _mm_mul_pd(_mm_set1_pd(se1), sej);
        const __m128d sr2_1 = _mm_mul_pd(_mm_mul_pd(sg1, sg1), ir2_1);
        const __m128d s6_1 = _mm_mul_pd(_mm_mul_pd(sr2_1, sr2_1), sr2_1), s12_1 = _mm_mul_pd(s6_1, s6_1);
        const __m128d c1 = _mm_mul_pd(_mm_mul_pd(_mm_set1_pd(qs1), qj), ir_1);
        ve1 = _mm_add_pd(ve1, _mm_add_pd(c1, _mm_mul_pd(_mm_mul_pd(v4, ep1), _mm_sub_pd(s12_1, s6_1))));
        const __m128d g1 = _mm_mul_pd(_mm_add_pd(c1, _mm_mul_pd(_mm_mul_pd(v24, ep1), _mm_sub_pd(_mm_mul_pd(_mm_set1_pd(2.0), s12_1), s6_1))), ir2_1);
        const __m128d gx1 = _mm_mul_pd(g1, dx1), gy1 = _mm_mul_pd(g1, dy1), gz1 = _mm_mul_pd(g1, dz1);
        vfx1 = _mm_add_pd(vfx1, gx1); vfy1 = _mm_add_pd(vfy1, gy1); vfz1 = _mm_add_pd(vfz1, gz1);

        _mm_storeu_pd(fx + j, _mm_sub_pd(_mm_loadu_pd(fx + j), _mm_add_pd(gx0, gx1)));
        _mm_storeu_pd(fy + j, _mm_sub_pd(_mm_loadu_pd(fy + j), _mm_add_pd(gy0, gy1)));
        _mm_storeu_pd(fz + j, _mm_sub_pd(_mm_loadu_pd(fz + j), _mm_add_pd(gz0, gz1)));
    }
    r.vfx0 = vfx0; r.vfy0 = vfy0; r.vfz0 = vfz0; r.ve0 = ve0;
    r.vfx1 = vfx1; r.vfy1 = vfy1; r.vfz1 = vfz1; r.ve1 = ve1;
    r.fx0 = fx0; r.fy0 = fy0; r.fz0 = fz0; r.e0 = e0;
    r.fx1 = fx1; r.fy1 = fy1; r.fz1 = fz1; r.e1 = e1;
    r.curJ = j;
}
#endif

#if defined(__AVX2__) || OMM_RELAX_X86_DYN
OMM_RELAX_AVX2_TARGET inline void stepSegAvx2Loop(
    double xi, double yi, double zi, double qsi, double hsi, double sei, int& j, int hi,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qv, const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz, NbSegAcc& a) {
    NbAccVec vfxi = a.vfxi, vfyi = a.vfyi, vfzi = a.vfzi, vei = a.vei;
    double fxi = a.fxi, fyi = a.fyi, fzi = a.fzi, ei = a.ei;
    for (; j + 3 < hi; j += 4) {
        const __m256d dx = _mm256_sub_pd(_mm256_set1_pd(xi), _mm256_loadu_pd(px + j));
        const __m256d dy = _mm256_sub_pd(_mm256_set1_pd(yi), _mm256_loadu_pd(py + j));
        const __m256d dz = _mm256_sub_pd(_mm256_set1_pd(zi), _mm256_loadu_pd(pz + j));
        const __m256d r2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
        const __m256d ok = _mm256_and_pd(_mm256_cmp_pd(r2, _mm256_setzero_pd(), _CMP_GT_OQ), _mm256_cmp_pd(r2, _mm256_set1_pd(INFINITY), _CMP_LT_OQ));
        if (_mm256_movemask_pd(ok) != 0xF) {
#if defined(__AVX2__)
            for (int k = 0; k < 4; k++) evalNbPairScalar(xi, yi, zi, qsi, hsi, sei, j + k, px, py, pz, qv, hs, se, fx, fy, fz, fxi, fyi, fzi, ei);
#else
            a.vfxi = vfxi; a.vfyi = vfyi; a.vfzi = vfzi; a.vei = vei;
            a.fxi = fxi; a.fyi = fyi; a.fzi = fzi; a.ei = ei;
            stepSegSse2One(xi, yi, zi, qsi, hsi, sei, j, px, py, pz, qv, hs, se, fx, fy, fz, a);
            stepSegSse2One(xi, yi, zi, qsi, hsi, sei, j + 2, px, py, pz, qv, hs, se, fx, fy, fz, a);
            vfxi = a.vfxi; vfyi = a.vfyi; vfzi = a.vfzi; vei = a.vei;
            fxi = a.fxi; fyi = a.fyi; fzi = a.fzi; ei = a.ei;
#endif
            continue;
        }
        const __m256d ir2 = _mm256_div_pd(_mm256_set1_pd(1.0), r2), ir = _mm256_sqrt_pd(ir2);
        const __m256d sg = _mm256_add_pd(_mm256_set1_pd(hsi), _mm256_loadu_pd(hs + j));
        const __m256d ep = _mm256_mul_pd(_mm256_set1_pd(sei), _mm256_loadu_pd(se + j));
        const __m256d sr2 = _mm256_mul_pd(_mm256_mul_pd(sg, sg), ir2);
        const __m256d s6 = _mm256_mul_pd(_mm256_mul_pd(sr2, sr2), sr2), s12 = _mm256_mul_pd(s6, s6);
        const __m256d coul = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(qsi), _mm256_loadu_pd(qv + j)), ir);
        const __m256d de = _mm256_add_pd(coul, _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(4.0), ep), _mm256_sub_pd(s12, s6)));
        const __m256d g = _mm256_mul_pd(_mm256_add_pd(coul, _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(24.0), ep), _mm256_sub_pd(_mm256_mul_pd(_mm256_set1_pd(2.0), s12), s6))), ir2);
        const __m256d gx = _mm256_mul_pd(g, dx), gy = _mm256_mul_pd(g, dy), gz = _mm256_mul_pd(g, dz);
        vei = OMM_RELAX_FOLD256(vei, de);
        vfxi = OMM_RELAX_FOLD256(vfxi, gx);
        vfyi = OMM_RELAX_FOLD256(vfyi, gy);
        vfzi = OMM_RELAX_FOLD256(vfzi, gz);
        _mm256_storeu_pd(fx + j, _mm256_sub_pd(_mm256_loadu_pd(fx + j), gx));
        _mm256_storeu_pd(fy + j, _mm256_sub_pd(_mm256_loadu_pd(fy + j), gy));
        _mm256_storeu_pd(fz + j, _mm256_sub_pd(_mm256_loadu_pd(fz + j), gz));
    }
    a.vfxi = vfxi; a.vfyi = vfyi; a.vfzi = vfzi; a.vei = vei;
    a.fxi = fxi; a.fyi = fyi; a.fzi = fzi; a.ei = ei;
}
OMM_RELAX_AVX2_TARGET inline void stepTail2Avx2Loop(
    NbRowAcc& r, int limit,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qs, const double* OMM_RELAX_RESTRICT qv,
    const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz) {
    const double x0 = px[r.i0], y0 = py[r.i0], z0 = pz[r.i0], qs0 = qs[r.i0], hs0 = hs[r.i0], se0 = se[r.i0];
    const double x1 = px[r.i1], y1 = py[r.i1], z1 = pz[r.i1], qs1 = qs[r.i1], hs1 = hs[r.i1], se1 = se[r.i1];
    NbAccVec vfx0 = r.vfx0, vfy0 = r.vfy0, vfz0 = r.vfz0, ve0 = r.ve0;
    NbAccVec vfx1 = r.vfx1, vfy1 = r.vfy1, vfz1 = r.vfz1, ve1 = r.ve1;
    double fx0 = r.fx0, fy0 = r.fy0, fz0 = r.fz0, e0 = r.e0;
    double fx1 = r.fx1, fy1 = r.fy1, fz1 = r.fz1, e1 = r.e1;
    int j = r.curJ;
    for (; j + 3 < limit; j += 4) {
        const __m256d xj = _mm256_loadu_pd(px + j), yj = _mm256_loadu_pd(py + j), zj = _mm256_loadu_pd(pz + j);
        const __m256d dx0 = _mm256_sub_pd(_mm256_set1_pd(x0), xj), dy0 = _mm256_sub_pd(_mm256_set1_pd(y0), yj), dz0 = _mm256_sub_pd(_mm256_set1_pd(z0), zj);
        const __m256d r2_0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx0, dx0), _mm256_mul_pd(dy0, dy0)), _mm256_mul_pd(dz0, dz0));
        const __m256d dx1 = _mm256_sub_pd(_mm256_set1_pd(x1), xj), dy1 = _mm256_sub_pd(_mm256_set1_pd(y1), yj), dz1 = _mm256_sub_pd(_mm256_set1_pd(z1), zj);
        const __m256d r2_1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx1, dx1), _mm256_mul_pd(dy1, dy1)), _mm256_mul_pd(dz1, dz1));
        const __m256d vzero = _mm256_setzero_pd(), vinf = _mm256_set1_pd(INFINITY);
        const __m256d ok0 = _mm256_and_pd(_mm256_cmp_pd(r2_0, vzero, _CMP_GT_OQ), _mm256_cmp_pd(r2_0, vinf, _CMP_LT_OQ));
        const __m256d ok1 = _mm256_and_pd(_mm256_cmp_pd(r2_1, vzero, _CMP_GT_OQ), _mm256_cmp_pd(r2_1, vinf, _CMP_LT_OQ));
        if (_mm256_movemask_pd(_mm256_and_pd(ok0, ok1)) != 0xF) {
#if defined(__AVX2__)
            for (int k = 0; k < 4; k++) {
                evalNbPairScalar(x0, y0, z0, qs0, hs0, se0, j + k, px, py, pz, qv, hs, se, fx, fy, fz, fx0, fy0, fz0, e0);
                evalNbPairScalar(x1, y1, z1, qs1, hs1, se1, j + k, px, py, pz, qv, hs, se, fx, fy, fz, fx1, fy1, fz1, e1);
            }
#else
            r.vfx0 = vfx0; r.vfy0 = vfy0; r.vfz0 = vfz0; r.ve0 = ve0;
            r.vfx1 = vfx1; r.vfy1 = vfy1; r.vfz1 = vfz1; r.ve1 = ve1;
            r.fx0 = fx0; r.fy0 = fy0; r.fz0 = fz0; r.e0 = e0;
            r.fx1 = fx1; r.fy1 = fy1; r.fz1 = fz1; r.e1 = e1;
            r.curJ = j;
            stepTail2Sse2Loop(r, j + 4, px, py, pz, qs, qv, hs, se, fx, fy, fz);
            vfx0 = r.vfx0; vfy0 = r.vfy0; vfz0 = r.vfz0; ve0 = r.ve0;
            vfx1 = r.vfx1; vfy1 = r.vfy1; vfz1 = r.vfz1; ve1 = r.ve1;
            fx0 = r.fx0; fy0 = r.fy0; fz0 = r.fz0; e0 = r.e0;
            fx1 = r.fx1; fy1 = r.fy1; fz1 = r.fz1; e1 = r.e1;
#endif
            continue;
        }
        const __m256d qj = _mm256_loadu_pd(qv + j), hsj = _mm256_loadu_pd(hs + j), sej = _mm256_loadu_pd(se + j);
        const __m256d vone = _mm256_set1_pd(1.0), v4 = _mm256_set1_pd(4.0), v24 = _mm256_set1_pd(24.0);
        const __m256d ir2_0 = _mm256_div_pd(vone, r2_0), ir_0 = _mm256_sqrt_pd(ir2_0);
        const __m256d sg0 = _mm256_add_pd(_mm256_set1_pd(hs0), hsj), ep0 = _mm256_mul_pd(_mm256_set1_pd(se0), sej);
        const __m256d sr2_0 = _mm256_mul_pd(_mm256_mul_pd(sg0, sg0), ir2_0);
        const __m256d s6_0 = _mm256_mul_pd(_mm256_mul_pd(sr2_0, sr2_0), sr2_0), s12_0 = _mm256_mul_pd(s6_0, s6_0);
        const __m256d c0 = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(qs0), qj), ir_0);
        const __m256d de0 = _mm256_add_pd(c0, _mm256_mul_pd(_mm256_mul_pd(v4, ep0), _mm256_sub_pd(s12_0, s6_0)));
        const __m256d g0 = _mm256_mul_pd(_mm256_add_pd(c0, _mm256_mul_pd(_mm256_mul_pd(v24, ep0), _mm256_sub_pd(_mm256_mul_pd(_mm256_set1_pd(2.0), s12_0), s6_0))), ir2_0);
        const __m256d gx0 = _mm256_mul_pd(g0, dx0), gy0 = _mm256_mul_pd(g0, dy0), gz0 = _mm256_mul_pd(g0, dz0);

        const __m256d ir2_1 = _mm256_div_pd(vone, r2_1), ir_1 = _mm256_sqrt_pd(ir2_1);
        const __m256d sg1 = _mm256_add_pd(_mm256_set1_pd(hs1), hsj), ep1 = _mm256_mul_pd(_mm256_set1_pd(se1), sej);
        const __m256d sr2_1 = _mm256_mul_pd(_mm256_mul_pd(sg1, sg1), ir2_1);
        const __m256d s6_1 = _mm256_mul_pd(_mm256_mul_pd(sr2_1, sr2_1), sr2_1), s12_1 = _mm256_mul_pd(s6_1, s6_1);
        const __m256d c1 = _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(qs1), qj), ir_1);
        const __m256d de1 = _mm256_add_pd(c1, _mm256_mul_pd(_mm256_mul_pd(v4, ep1), _mm256_sub_pd(s12_1, s6_1)));
        const __m256d g1 = _mm256_mul_pd(_mm256_add_pd(c1, _mm256_mul_pd(_mm256_mul_pd(v24, ep1), _mm256_sub_pd(_mm256_mul_pd(_mm256_set1_pd(2.0), s12_1), s6_1))), ir2_1);
        const __m256d gx1 = _mm256_mul_pd(g1, dx1), gy1 = _mm256_mul_pd(g1, dy1), gz1 = _mm256_mul_pd(g1, dz1);

        ve0 = OMM_RELAX_FOLD256(ve0, de0); vfx0 = OMM_RELAX_FOLD256(vfx0, gx0); vfy0 = OMM_RELAX_FOLD256(vfy0, gy0); vfz0 = OMM_RELAX_FOLD256(vfz0, gz0);
        ve1 = OMM_RELAX_FOLD256(ve1, de1); vfx1 = OMM_RELAX_FOLD256(vfx1, gx1); vfy1 = OMM_RELAX_FOLD256(vfy1, gy1); vfz1 = OMM_RELAX_FOLD256(vfz1, gz1);

        _mm256_storeu_pd(fx + j, _mm256_sub_pd(_mm256_loadu_pd(fx + j), _mm256_add_pd(gx0, gx1)));
        _mm256_storeu_pd(fy + j, _mm256_sub_pd(_mm256_loadu_pd(fy + j), _mm256_add_pd(gy0, gy1)));
        _mm256_storeu_pd(fz + j, _mm256_sub_pd(_mm256_loadu_pd(fz + j), _mm256_add_pd(gz0, gz1)));
    }
    r.vfx0 = vfx0; r.vfy0 = vfy0; r.vfz0 = vfz0; r.ve0 = ve0;
    r.vfx1 = vfx1; r.vfy1 = vfy1; r.vfz1 = vfz1; r.ve1 = ve1;
    r.fx0 = fx0; r.fy0 = fy0; r.fz0 = fz0; r.e0 = e0;
    r.fx1 = fx1; r.fy1 = fy1; r.fz1 = fz1; r.e1 = e1;
    r.curJ = j;
}
#endif

#if OMM_RELAX_X86_DYN
OMM_RELAX_AVX512_TARGET inline void stepSegAvx512Loop(
    double xi, double yi, double zi, double qsi, double hsi, double sei, int& j, int hi,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qv, const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz, NbSegAcc& a) {
    const __m512d vxi = _mm512_set1_pd(xi), vyi = _mm512_set1_pd(yi), vzi = _mm512_set1_pd(zi);
    const __m512d vqsi = _mm512_set1_pd(qsi), vhsi = _mm512_set1_pd(hsi), vsei = _mm512_set1_pd(sei);
    const __m512d vzero = _mm512_setzero_pd(), vinf = _mm512_set1_pd(INFINITY);
    const __m512d vone = _mm512_set1_pd(1.0), v2 = _mm512_set1_pd(2.0), v4 = _mm512_set1_pd(4.0), v24 = _mm512_set1_pd(24.0);
    for (; j + 7 < hi; j += 8) {
        const __m512d dx = _mm512_sub_pd(vxi, _mm512_loadu_pd(px + j));
        const __m512d dy = _mm512_sub_pd(vyi, _mm512_loadu_pd(py + j));
        const __m512d dz = _mm512_sub_pd(vzi, _mm512_loadu_pd(pz + j));
        const __m512d r2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
        const unsigned int ok = (unsigned int)_mm512_cmp_pd_mask(r2, vzero, _CMP_GT_OQ) & (unsigned int)_mm512_cmp_pd_mask(r2, vinf, _CMP_LT_OQ);
        if (ok != 0xFFu) {
            int sub = j;
            stepSegAvx2Loop(xi, yi, zi, qsi, hsi, sei, sub, j + 8, px, py, pz, qv, hs, se, fx, fy, fz, a);
            continue;
        }
        const __m512d ir2 = _mm512_div_pd(vone, r2), ir = _mm512_sqrt_pd(ir2);
        const __m512d sg = _mm512_add_pd(vhsi, _mm512_loadu_pd(hs + j));
        const __m512d ep = _mm512_mul_pd(vsei, _mm512_loadu_pd(se + j));
        const __m512d sr2 = _mm512_mul_pd(_mm512_mul_pd(sg, sg), ir2);
        const __m512d s6 = _mm512_mul_pd(_mm512_mul_pd(sr2, sr2), sr2), s12 = _mm512_mul_pd(s6, s6);
        const __m512d coul = _mm512_mul_pd(_mm512_mul_pd(vqsi, _mm512_loadu_pd(qv + j)), ir);
        const __m512d de = _mm512_add_pd(coul, _mm512_mul_pd(_mm512_mul_pd(v4, ep), _mm512_sub_pd(s12, s6)));
        const __m512d g = _mm512_mul_pd(_mm512_add_pd(coul, _mm512_mul_pd(_mm512_mul_pd(v24, ep), _mm512_sub_pd(_mm512_mul_pd(v2, s12), s6))), ir2);
        const __m512d gx = _mm512_mul_pd(g, dx), gy = _mm512_mul_pd(g, dy), gz = _mm512_mul_pd(g, dz);
        a.vei = OMM_RELAX_FOLD512(a.vei, de);
        a.vfxi = OMM_RELAX_FOLD512(a.vfxi, gx);
        a.vfyi = OMM_RELAX_FOLD512(a.vfyi, gy);
        a.vfzi = OMM_RELAX_FOLD512(a.vfzi, gz);
        _mm512_storeu_pd(fx + j, _mm512_sub_pd(_mm512_loadu_pd(fx + j), gx));
        _mm512_storeu_pd(fy + j, _mm512_sub_pd(_mm512_loadu_pd(fy + j), gy));
        _mm512_storeu_pd(fz + j, _mm512_sub_pd(_mm512_loadu_pd(fz + j), gz));
    }
}
OMM_RELAX_AVX512_TARGET inline void stepTail2Avx512Loop(
    NbRowAcc& r, int limit,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qs, const double* OMM_RELAX_RESTRICT qv,
    const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz) {
    const __m512d vx0 = _mm512_set1_pd(px[r.i0]), vy0 = _mm512_set1_pd(py[r.i0]), vz0 = _mm512_set1_pd(pz[r.i0]);
    const __m512d vqs0 = _mm512_set1_pd(qs[r.i0]), vhs0 = _mm512_set1_pd(hs[r.i0]), vse0 = _mm512_set1_pd(se[r.i0]);
    const __m512d vx1 = _mm512_set1_pd(px[r.i1]), vy1 = _mm512_set1_pd(py[r.i1]), vz1 = _mm512_set1_pd(pz[r.i1]);
    const __m512d vqs1 = _mm512_set1_pd(qs[r.i1]), vhs1 = _mm512_set1_pd(hs[r.i1]), vse1 = _mm512_set1_pd(se[r.i1]);
    const __m512d vzero = _mm512_setzero_pd(), vinf = _mm512_set1_pd(INFINITY);
    const __m512d vone = _mm512_set1_pd(1.0), v2 = _mm512_set1_pd(2.0), v4 = _mm512_set1_pd(4.0), v24 = _mm512_set1_pd(24.0);
    NbAccVec vfx0 = r.vfx0, vfy0 = r.vfy0, vfz0 = r.vfz0, ve0 = r.ve0;
    NbAccVec vfx1 = r.vfx1, vfy1 = r.vfy1, vfz1 = r.vfz1, ve1 = r.ve1;
    int j = r.curJ;
    for (; j + 7 < limit; j += 8) {
        const __m512d xj = _mm512_loadu_pd(px + j), yj = _mm512_loadu_pd(py + j), zj = _mm512_loadu_pd(pz + j);
        const __m512d dx0 = _mm512_sub_pd(vx0, xj), dy0 = _mm512_sub_pd(vy0, yj), dz0 = _mm512_sub_pd(vz0, zj);
        const __m512d r2_0 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx0, dx0), _mm512_mul_pd(dy0, dy0)), _mm512_mul_pd(dz0, dz0));
        const __m512d dx1 = _mm512_sub_pd(vx1, xj), dy1 = _mm512_sub_pd(vy1, yj), dz1 = _mm512_sub_pd(vz1, zj);
        const __m512d r2_1 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx1, dx1), _mm512_mul_pd(dy1, dy1)), _mm512_mul_pd(dz1, dz1));
        const unsigned int ok = (unsigned int)_mm512_cmp_pd_mask(r2_0, vzero, _CMP_GT_OQ) & (unsigned int)_mm512_cmp_pd_mask(r2_0, vinf, _CMP_LT_OQ) &
                                (unsigned int)_mm512_cmp_pd_mask(r2_1, vzero, _CMP_GT_OQ) & (unsigned int)_mm512_cmp_pd_mask(r2_1, vinf, _CMP_LT_OQ);
        if (ok != 0xFFu) {
            r.vfx0 = vfx0; r.vfy0 = vfy0; r.vfz0 = vfz0; r.ve0 = ve0;
            r.vfx1 = vfx1; r.vfy1 = vfy1; r.vfz1 = vfz1; r.ve1 = ve1;
            r.curJ = j;
            stepTail2Avx2Loop(r, j + 8, px, py, pz, qs, qv, hs, se, fx, fy, fz);
            vfx0 = r.vfx0; vfy0 = r.vfy0; vfz0 = r.vfz0; ve0 = r.ve0;
            vfx1 = r.vfx1; vfy1 = r.vfy1; vfz1 = r.vfz1; ve1 = r.ve1;
            continue;
        }
        const __m512d qj = _mm512_loadu_pd(qv + j), hsj = _mm512_loadu_pd(hs + j), sej = _mm512_loadu_pd(se + j);
        const __m512d ir2_0 = _mm512_div_pd(vone, r2_0), ir_0 = _mm512_sqrt_pd(ir2_0);
        const __m512d sg0 = _mm512_add_pd(vhs0, hsj), ep0 = _mm512_mul_pd(vse0, sej);
        const __m512d sr2_0 = _mm512_mul_pd(_mm512_mul_pd(sg0, sg0), ir2_0);
        const __m512d s6_0 = _mm512_mul_pd(_mm512_mul_pd(sr2_0, sr2_0), sr2_0), s12_0 = _mm512_mul_pd(s6_0, s6_0);
        const __m512d c0 = _mm512_mul_pd(_mm512_mul_pd(vqs0, qj), ir_0);
        const __m512d de0 = _mm512_add_pd(c0, _mm512_mul_pd(_mm512_mul_pd(v4, ep0), _mm512_sub_pd(s12_0, s6_0)));
        const __m512d g0 = _mm512_mul_pd(_mm512_add_pd(c0, _mm512_mul_pd(_mm512_mul_pd(v24, ep0), _mm512_sub_pd(_mm512_mul_pd(v2, s12_0), s6_0))), ir2_0);
        const __m512d gx0 = _mm512_mul_pd(g0, dx0), gy0 = _mm512_mul_pd(g0, dy0), gz0 = _mm512_mul_pd(g0, dz0);

        const __m512d ir2_1 = _mm512_div_pd(vone, r2_1), ir_1 = _mm512_sqrt_pd(ir2_1);
        const __m512d sg1 = _mm512_add_pd(vhs1, hsj), ep1 = _mm512_mul_pd(vse1, sej);
        const __m512d sr2_1 = _mm512_mul_pd(_mm512_mul_pd(sg1, sg1), ir2_1);
        const __m512d s6_1 = _mm512_mul_pd(_mm512_mul_pd(sr2_1, sr2_1), sr2_1), s12_1 = _mm512_mul_pd(s6_1, s6_1);
        const __m512d c1 = _mm512_mul_pd(_mm512_mul_pd(vqs1, qj), ir_1);
        const __m512d de1 = _mm512_add_pd(c1, _mm512_mul_pd(_mm512_mul_pd(v4, ep1), _mm512_sub_pd(s12_1, s6_1)));
        const __m512d g1 = _mm512_mul_pd(_mm512_add_pd(c1, _mm512_mul_pd(_mm512_mul_pd(v24, ep1), _mm512_sub_pd(_mm512_mul_pd(v2, s12_1), s6_1))), ir2_1);
        const __m512d gx1 = _mm512_mul_pd(g1, dx1), gy1 = _mm512_mul_pd(g1, dy1), gz1 = _mm512_mul_pd(g1, dz1);

        ve0 = OMM_RELAX_FOLD512(ve0, de0); vfx0 = OMM_RELAX_FOLD512(vfx0, gx0); vfy0 = OMM_RELAX_FOLD512(vfy0, gy0); vfz0 = OMM_RELAX_FOLD512(vfz0, gz0);
        ve1 = OMM_RELAX_FOLD512(ve1, de1); vfx1 = OMM_RELAX_FOLD512(vfx1, gx1); vfy1 = OMM_RELAX_FOLD512(vfy1, gy1); vfz1 = OMM_RELAX_FOLD512(vfz1, gz1);

        _mm512_storeu_pd(fx + j, _mm512_sub_pd(_mm512_loadu_pd(fx + j), _mm512_add_pd(gx0, gx1)));
        _mm512_storeu_pd(fy + j, _mm512_sub_pd(_mm512_loadu_pd(fy + j), _mm512_add_pd(gy0, gy1)));
        _mm512_storeu_pd(fz + j, _mm512_sub_pd(_mm512_loadu_pd(fz + j), _mm512_add_pd(gz0, gz1)));
    }
    r.vfx0 = vfx0; r.vfy0 = vfy0; r.vfz0 = vfz0; r.ve0 = ve0;
    r.vfx1 = vfx1; r.vfy1 = vfy1; r.vfz1 = vfz1; r.ve1 = ve1;
    r.curJ = j;
}
#endif

#undef OMM_RELAX_FOLD512
#undef OMM_RELAX_FOLD256
#undef OMM_RELAX_AVX2_TARGET
#undef OMM_RELAX_DYN_AVX2_TARGET
#undef OMM_RELAX_AVX512_TARGET
#undef OMM_RELAX_NO_FMA_CONTRACT

inline void evalNbSegment(
    int i, int lo, int hi,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qs, const double* OMM_RELAX_RESTRICT qv,
    const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz,
    double& fxi, double& fyi, double& fzi, double& ei) {
    const double xi = px[i], yi = py[i], zi = pz[i], qsi = qs[i], hsi = hs[i], sei = se[i];
    NbSegAcc a{nbZeroAcc(), nbZeroAcc(), nbZeroAcc(), nbZeroAcc(), fxi, fyi, fzi, ei};
    int j = lo;
#if OMM_RELAX_X86_DYN
    const int lvl = x86SimdLevel();
    if (lvl >= 2 && j + 7 < hi) stepSegAvx512Loop(xi, yi, zi, qsi, hsi, sei, j, hi, px, py, pz, qv, hs, se, fx, fy, fz, a);
#if !defined(__AVX2__)
    if (lvl >= 1 && j + 3 < hi) stepSegAvx2Loop(xi, yi, zi, qsi, hsi, sei, j, hi, px, py, pz, qv, hs, se, fx, fy, fz, a);
#endif
#endif
#if defined(__AVX2__)
    stepSegAvx2Loop(xi, yi, zi, qsi, hsi, sei, j, hi, px, py, pz, qv, hs, se, fx, fy, fz, a);
#else
    for (; j + 1 < hi; j += 2) stepSegSse2One(xi, yi, zi, qsi, hsi, sei, j, px, py, pz, qv, hs, se, fx, fy, fz, a);
#endif
    double lfxi = a.fxi + nbHsumAcc(a.vfxi), lfyi = a.fyi + nbHsumAcc(a.vfyi), lfzi = a.fzi + nbHsumAcc(a.vfzi), lei = a.ei + nbHsumAcc(a.vei);
    for (; j < hi; j++) evalNbPairScalar(xi, yi, zi, qsi, hsi, sei, j, px, py, pz, qv, hs, se, fx, fy, fz, lfxi, lfyi, lfzi, lei);
    fxi = lfxi; fyi = lfyi; fzi = lfzi; ei = lei;
}
inline void advanceRowPair(
    NbRowAcc& r, int limit, int lvl,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qs, const double* OMM_RELAX_RESTRICT qv,
    const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz) {
#if OMM_RELAX_X86_DYN
    if (lvl >= 2) { stepTail2Avx512Loop(r, limit, px, py, pz, qs, qv, hs, se, fx, fy, fz); return; }
#if !defined(__AVX2__)
    if (lvl == 1) { stepTail2Avx2Loop(r, limit, px, py, pz, qs, qv, hs, se, fx, fy, fz); return; }
#endif
#else
    (void)lvl;
#endif
#if defined(__AVX2__)
    stepTail2Avx2Loop(r, limit, px, py, pz, qs, qv, hs, se, fx, fy, fz);
#else
    stepTail2Sse2Loop(r, limit, px, py, pz, qs, qv, hs, se, fx, fy, fz);
#endif
}
inline void finishRowPair(
    NbRowAcc& r, int n, int lvl,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qs, const double* OMM_RELAX_RESTRICT qv,
    const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz) {
    if (r.split >= n) return;
    advanceRowPair(r, n, lvl, px, py, pz, qs, qv, hs, se, fx, fy, fz);
#if defined(__AVX2__)
    if (r.curJ + 3 < n) stepTail2Avx2Loop(r, n, px, py, pz, qs, qv, hs, se, fx, fy, fz);
#else
#if OMM_RELAX_X86_DYN
    if (lvl >= 1 && r.curJ + 3 < n) stepTail2Avx2Loop(r, n, px, py, pz, qs, qv, hs, se, fx, fy, fz);
#endif
    if (r.curJ + 1 < n) stepTail2Sse2Loop(r, n, px, py, pz, qs, qv, hs, se, fx, fy, fz);
#endif
    double fx0 = r.fx0 + nbHsumAcc(r.vfx0), fy0 = r.fy0 + nbHsumAcc(r.vfy0), fz0 = r.fz0 + nbHsumAcc(r.vfz0), e0 = r.e0 + nbHsumAcc(r.ve0);
    double fx1 = r.fx1 + nbHsumAcc(r.vfx1), fy1 = r.fy1 + nbHsumAcc(r.vfy1), fz1 = r.fz1 + nbHsumAcc(r.vfz1), e1 = r.e1 + nbHsumAcc(r.ve1);
    const double x0 = px[r.i0], y0 = py[r.i0], z0 = pz[r.i0], qs0 = qs[r.i0], hs0 = hs[r.i0], se0 = se[r.i0];
    const double x1 = px[r.i1], y1 = py[r.i1], z1 = pz[r.i1], qs1 = qs[r.i1], hs1 = hs[r.i1], se1 = se[r.i1];
    for (int j = r.curJ; j < n; j++) {
        evalNbPairScalar(x0, y0, z0, qs0, hs0, se0, j, px, py, pz, qv, hs, se, fx, fy, fz, fx0, fy0, fz0, e0);
        evalNbPairScalar(x1, y1, z1, qs1, hs1, se1, j, px, py, pz, qv, hs, se, fx, fy, fz, fx1, fy1, fz1, e1);
    }
    r.fx0 = fx0; r.fy0 = fy0; r.fz0 = fz0; r.e0 = e0;
    r.fx1 = fx1; r.fy1 = fy1; r.fz1 = fz1; r.e1 = e1;
}

#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
struct NbRowAcc {
    double fx0, fy0, fz0, e0, fx1, fy1, fz1, e1;
    int i0, i1, split, curJ;
};
inline void initRowAcc(NbRowAcc& r, int i0, int i1, int split,
                       double fx0, double fy0, double fz0, double e0,
                       double fx1, double fy1, double fz1, double e1) {
    r.fx0 = fx0; r.fy0 = fy0; r.fz0 = fz0; r.e0 = e0;
    r.fx1 = fx1; r.fy1 = fy1; r.fz1 = fz1; r.e1 = e1;
    r.i0 = i0; r.i1 = i1; r.split = split; r.curJ = split;
}
inline void evalNbSegment(
    int i, int lo, int hi,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qs, const double* OMM_RELAX_RESTRICT qv,
    const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz,
    double& fxi, double& fyi, double& fzi, double& ei) {
    const double xi = px[i], yi = py[i], zi = pz[i], qsi = qs[i], hsi = hs[i], sei = se[i];
    const float64x2_t vxi = vdupq_n_f64(xi), vyi = vdupq_n_f64(yi), vzi = vdupq_n_f64(zi);
    const float64x2_t vqsi = vdupq_n_f64(qsi), vhsi = vdupq_n_f64(hsi), vsei = vdupq_n_f64(sei);
    const float64x2_t vzero = vdupq_n_f64(0.0), vinf = vdupq_n_f64(INFINITY);
    const float64x2_t vone = vdupq_n_f64(1.0), v2 = vdupq_n_f64(2.0), v4 = vdupq_n_f64(4.0), v24 = vdupq_n_f64(24.0);
    int j = lo;
    for (; j + 1 < hi; j += 2) {
        const float64x2_t dx = vxi - vld1q_f64(px + j), dy = vyi - vld1q_f64(py + j), dz = vzi - vld1q_f64(pz + j);
        const float64x2_t r2 = dx * dx + dy * dy + dz * dz;
        const uint64x2_t ok = vandq_u64(vcgtq_f64(r2, vzero), vcltq_f64(r2, vinf));
        if ((vgetq_lane_u64(ok, 0) & vgetq_lane_u64(ok, 1)) == 0) {
            evalNbPairScalar(xi, yi, zi, qsi, hsi, sei, j, px, py, pz, qv, hs, se, fx, fy, fz, fxi, fyi, fzi, ei);
            evalNbPairScalar(xi, yi, zi, qsi, hsi, sei, j + 1, px, py, pz, qv, hs, se, fx, fy, fz, fxi, fyi, fzi, ei);
            continue;
        }
        const float64x2_t ir2 = vone / r2, ir = vsqrtq_f64(ir2);
        const float64x2_t sg = vhsi + vld1q_f64(hs + j), ep = vsei * vld1q_f64(se + j);
        const float64x2_t sr2 = sg * sg * ir2, s6 = sr2 * sr2 * sr2, s12 = s6 * s6;
        const float64x2_t coul = vqsi * vld1q_f64(qv + j) * ir;
        const float64x2_t de = coul + v4 * ep * (s12 - s6);
        const float64x2_t g = (coul + v24 * ep * (v2 * s12 - s6)) * ir2;
        const float64x2_t gx = g * dx, gy = g * dy, gz = g * dz;
        ei = (ei + vgetq_lane_f64(de, 0)) + vgetq_lane_f64(de, 1);
        fxi = (fxi + vgetq_lane_f64(gx, 0)) + vgetq_lane_f64(gx, 1);
        fyi = (fyi + vgetq_lane_f64(gy, 0)) + vgetq_lane_f64(gy, 1);
        fzi = (fzi + vgetq_lane_f64(gz, 0)) + vgetq_lane_f64(gz, 1);
        vst1q_f64(fx + j, vld1q_f64(fx + j) - gx);
        vst1q_f64(fy + j, vld1q_f64(fy + j) - gy);
        vst1q_f64(fz + j, vld1q_f64(fz + j) - gz);
    }
    for (; j < hi; j++) evalNbPairScalar(xi, yi, zi, qsi, hsi, sei, j, px, py, pz, qv, hs, se, fx, fy, fz, fxi, fyi, fzi, ei);
}
inline void advanceRowPair(
    NbRowAcc& r, int limit, int,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qs, const double* OMM_RELAX_RESTRICT qv,
    const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz) {
    const double x0 = px[r.i0], y0 = py[r.i0], z0 = pz[r.i0], qs0 = qs[r.i0], hs0 = hs[r.i0], se0 = se[r.i0];
    const double x1 = px[r.i1], y1 = py[r.i1], z1 = pz[r.i1], qs1 = qs[r.i1], hs1 = hs[r.i1], se1 = se[r.i1];
    const float64x2_t vx0 = vdupq_n_f64(x0), vy0 = vdupq_n_f64(y0), vz0 = vdupq_n_f64(z0);
    const float64x2_t vqs0 = vdupq_n_f64(qs0), vhs0 = vdupq_n_f64(hs0), vse0 = vdupq_n_f64(se0);
    const float64x2_t vx1 = vdupq_n_f64(x1), vy1 = vdupq_n_f64(y1), vz1 = vdupq_n_f64(z1);
    const float64x2_t vqs1 = vdupq_n_f64(qs1), vhs1 = vdupq_n_f64(hs1), vse1 = vdupq_n_f64(se1);
    const float64x2_t vzero = vdupq_n_f64(0.0), vinf = vdupq_n_f64(INFINITY);
    const float64x2_t vone = vdupq_n_f64(1.0), v2 = vdupq_n_f64(2.0), v4 = vdupq_n_f64(4.0), v24 = vdupq_n_f64(24.0);
    double fx0 = r.fx0, fy0 = r.fy0, fz0 = r.fz0, e0 = r.e0;
    double fx1 = r.fx1, fy1 = r.fy1, fz1 = r.fz1, e1 = r.e1;
    int j = r.curJ;
    for (; j + 1 < limit; j += 2) {
        const float64x2_t xj = vld1q_f64(px + j), yj = vld1q_f64(py + j), zj = vld1q_f64(pz + j);
        const float64x2_t dx0 = vx0 - xj, dy0 = vy0 - yj, dz0 = vz0 - zj;
        const float64x2_t r2_0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
        const float64x2_t dx1 = vx1 - xj, dy1 = vy1 - yj, dz1 = vz1 - zj;
        const float64x2_t r2_1 = dx1 * dx1 + dy1 * dy1 + dz1 * dz1;
        const uint64x2_t ok0 = vandq_u64(vcgtq_f64(r2_0, vzero), vcltq_f64(r2_0, vinf));
        const uint64x2_t ok1 = vandq_u64(vcgtq_f64(r2_1, vzero), vcltq_f64(r2_1, vinf));
        const uint64x2_t ok = vandq_u64(ok0, ok1);
        if ((vgetq_lane_u64(ok, 0) & vgetq_lane_u64(ok, 1)) == 0) {
            for (int k = 0; k < 2; k++) {
                evalNbPairScalar(x0, y0, z0, qs0, hs0, se0, j + k, px, py, pz, qv, hs, se, fx, fy, fz, fx0, fy0, fz0, e0);
                evalNbPairScalar(x1, y1, z1, qs1, hs1, se1, j + k, px, py, pz, qv, hs, se, fx, fy, fz, fx1, fy1, fz1, e1);
            }
            continue;
        }
        const float64x2_t qj = vld1q_f64(qv + j), hsj = vld1q_f64(hs + j), sej = vld1q_f64(se + j);
        const float64x2_t ir2_0 = vone / r2_0, ir_0 = vsqrtq_f64(ir2_0);
        const float64x2_t sg0 = vhs0 + hsj, ep0 = vse0 * sej;
        const float64x2_t sr2_0 = sg0 * sg0 * ir2_0, s6_0 = sr2_0 * sr2_0 * sr2_0, s12_0 = s6_0 * s6_0;
        const float64x2_t c0 = vqs0 * qj * ir_0;
        const float64x2_t de0 = c0 + v4 * ep0 * (s12_0 - s6_0);
        const float64x2_t g0 = (c0 + v24 * ep0 * (v2 * s12_0 - s6_0)) * ir2_0;
        const float64x2_t gx0 = g0 * dx0, gy0 = g0 * dy0, gz0 = g0 * dz0;

        const float64x2_t ir2_1 = vone / r2_1, ir_1 = vsqrtq_f64(ir2_1);
        const float64x2_t sg1 = vhs1 + hsj, ep1 = vse1 * sej;
        const float64x2_t sr2_1 = sg1 * sg1 * ir2_1, s6_1 = sr2_1 * sr2_1 * sr2_1, s12_1 = s6_1 * s6_1;
        const float64x2_t c1 = vqs1 * qj * ir_1;
        const float64x2_t de1 = c1 + v4 * ep1 * (s12_1 - s6_1);
        const float64x2_t g1 = (c1 + v24 * ep1 * (v2 * s12_1 - s6_1)) * ir2_1;
        const float64x2_t gx1 = g1 * dx1, gy1 = g1 * dy1, gz1 = g1 * dz1;

        e0 = (e0 + vgetq_lane_f64(de0, 0)) + vgetq_lane_f64(de0, 1);
        fx0 = (fx0 + vgetq_lane_f64(gx0, 0)) + vgetq_lane_f64(gx0, 1);
        fy0 = (fy0 + vgetq_lane_f64(gy0, 0)) + vgetq_lane_f64(gy0, 1);
        fz0 = (fz0 + vgetq_lane_f64(gz0, 0)) + vgetq_lane_f64(gz0, 1);
        e1 = (e1 + vgetq_lane_f64(de1, 0)) + vgetq_lane_f64(de1, 1);
        fx1 = (fx1 + vgetq_lane_f64(gx1, 0)) + vgetq_lane_f64(gx1, 1);
        fy1 = (fy1 + vgetq_lane_f64(gy1, 0)) + vgetq_lane_f64(gy1, 1);
        fz1 = (fz1 + vgetq_lane_f64(gz1, 0)) + vgetq_lane_f64(gz1, 1);

        vst1q_f64(fx + j, (vld1q_f64(fx + j) - gx0) - gx1);
        vst1q_f64(fy + j, (vld1q_f64(fy + j) - gy0) - gy1);
        vst1q_f64(fz + j, (vld1q_f64(fz + j) - gz0) - gz1);
    }
    r.fx0 = fx0; r.fy0 = fy0; r.fz0 = fz0; r.e0 = e0;
    r.fx1 = fx1; r.fy1 = fy1; r.fz1 = fz1; r.e1 = e1;
    r.curJ = j;
}
inline void finishRowPair(
    NbRowAcc& r, int n, int lvl,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qs, const double* OMM_RELAX_RESTRICT qv,
    const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz) {
    if (r.split >= n) return;
    advanceRowPair(r, n, lvl, px, py, pz, qs, qv, hs, se, fx, fy, fz);
    const double x0 = px[r.i0], y0 = py[r.i0], z0 = pz[r.i0], qs0 = qs[r.i0], hs0 = hs[r.i0], se0 = se[r.i0];
    const double x1 = px[r.i1], y1 = py[r.i1], z1 = pz[r.i1], qs1 = qs[r.i1], hs1 = hs[r.i1], se1 = se[r.i1];
    for (int j = r.curJ; j < n; j++) {
        evalNbPairScalar(x0, y0, z0, qs0, hs0, se0, j, px, py, pz, qv, hs, se, fx, fy, fz, r.fx0, r.fy0, r.fz0, r.e0);
        evalNbPairScalar(x1, y1, z1, qs1, hs1, se1, j, px, py, pz, qv, hs, se, fx, fy, fz, r.fx1, r.fy1, r.fz1, r.e1);
    }
}

#else
struct NbRowAcc {
    double fx0, fy0, fz0, e0, fx1, fy1, fz1, e1;
    int i0, i1, split, curJ;
};
inline void initRowAcc(NbRowAcc& r, int i0, int i1, int split,
                       double fx0, double fy0, double fz0, double e0,
                       double fx1, double fy1, double fz1, double e1) {
    r.fx0 = fx0; r.fy0 = fy0; r.fz0 = fz0; r.e0 = e0;
    r.fx1 = fx1; r.fy1 = fy1; r.fz1 = fz1; r.e1 = e1;
    r.i0 = i0; r.i1 = i1; r.split = split; r.curJ = split;
}
inline void evalNbSegment(
    int i, int lo, int hi,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qs, const double* OMM_RELAX_RESTRICT qv,
    const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz,
    double& fxi, double& fyi, double& fzi, double& ei) {
    const double xi = px[i], yi = py[i], zi = pz[i], qsi = qs[i], hsi = hs[i], sei = se[i];
    for (int j = lo; j < hi; j++) evalNbPairScalar(xi, yi, zi, qsi, hsi, sei, j, px, py, pz, qv, hs, se, fx, fy, fz, fxi, fyi, fzi, ei);
}
inline void advanceRowPair(
    NbRowAcc& r, int limit, int,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qs, const double* OMM_RELAX_RESTRICT qv,
    const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz) {
    const double x0 = px[r.i0], y0 = py[r.i0], z0 = pz[r.i0], qs0 = qs[r.i0], hs0 = hs[r.i0], se0 = se[r.i0];
    const double x1 = px[r.i1], y1 = py[r.i1], z1 = pz[r.i1], qs1 = qs[r.i1], hs1 = hs[r.i1], se1 = se[r.i1];
    int j = r.curJ;
    for (; j < limit; j++) {
        evalNbPairScalar(x0, y0, z0, qs0, hs0, se0, j, px, py, pz, qv, hs, se, fx, fy, fz, r.fx0, r.fy0, r.fz0, r.e0);
        evalNbPairScalar(x1, y1, z1, qs1, hs1, se1, j, px, py, pz, qv, hs, se, fx, fy, fz, r.fx1, r.fy1, r.fz1, r.e1);
    }
    r.curJ = j;
}
inline void finishRowPair(
    NbRowAcc& r, int n, int lvl,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qs, const double* OMM_RELAX_RESTRICT qv,
    const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz) {
    if (r.split >= n) return;
    advanceRowPair(r, n, lvl, px, py, pz, qs, qv, hs, se, fx, fy, fz);
}
#endif

// 2D L1D-cache-blocked evaluation of row-pairs [pBegin, pEnd) preserving exact pairwise and reduction order.
template <class EvalPrefixFn>
inline double evalNbBandBlocked(
    int pBegin, int pEnd, int n, int lvl, const int* OMM_RELAX_RESTRICT pairSplit,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qs, const double* OMM_RELAX_RESTRICT qv,
    const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz,
    EvalPrefixFn&& evalPrefix) {
    constexpr int kTileP = 12;
    constexpr int kBlockJ = 320;   // 9 * 320 * 8B = 23 KB < 32 KB L1D; > kTileP * 7 = 84 max alignment shrink
    NbRowAcc rows[kTileP];
    double bandE = 0.0;
    for (int p0 = pBegin; p0 < pEnd; p0 += kTileP) {
        const int p1 = std::min(p0 + kTileP, pEnd);
        const int cnt = p1 - p0;
        int tileSplit = 0;
        for (int k = 0; k < cnt; k++) if (pairSplit[p0 + k] > tileSplit) tileSplit = pairSplit[p0 + k];
        if (tileSplit + kBlockJ >= n) {
            for (int k = 0; k < cnt; k++) {
                const int p = p0 + k, i0 = 2 * p, i1 = i0 + 1, sp = pairSplit[p];
                double fx0 = 0, fy0 = 0, fz0 = 0, e0 = 0, fx1 = 0, fy1 = 0, fz1 = 0, e1 = 0;
                evalPrefix(i0, sp, fx, fy, fz, fx0, fy0, fz0, e0);
                evalPrefix(i1, sp, fx, fy, fz, fx1, fy1, fz1, e1);
                NbRowAcc r;
                initRowAcc(r, i0, i1, sp, fx0, fy0, fz0, e0, fx1, fy1, fz1, e1);
                finishRowPair(r, n, lvl, px, py, pz, qs, qv, hs, se, fx, fy, fz);
                fx[i0] += r.fx0; fy[i0] += r.fy0; fz[i0] += r.fz0;
                fx[i1] += r.fx1; fy[i1] += r.fy1; fz[i1] += r.fz1;
                bandE += r.e0 + r.e1;
            }
            continue;
        }
        int limit = tileSplit + kBlockJ;
        for (int k = 0; k < cnt; k++) {
            const int p = p0 + k, i0 = 2 * p, i1 = i0 + 1, sp = pairSplit[p];
            double fx0 = 0, fy0 = 0, fz0 = 0, e0 = 0, fx1 = 0, fy1 = 0, fz1 = 0, e1 = 0;
            evalPrefix(i0, sp, fx, fy, fz, fx0, fy0, fz0, e0);
            evalPrefix(i1, sp, fx, fy, fz, fx1, fy1, fz1, e1);
            initRowAcc(rows[k], i0, i1, sp, fx0, fy0, fz0, e0, fx1, fy1, fz1, e1);
            advanceRowPair(rows[k], limit, lvl, px, py, pz, qs, qv, hs, se, fx, fy, fz);
            limit = rows[k].curJ;
        }
        for (int nextEnd = rows[0].curJ + kBlockJ; nextEnd < n; nextEnd = rows[0].curJ + kBlockJ) {
            limit = nextEnd;
            for (int k = 0; k < cnt; k++) {
                advanceRowPair(rows[k], limit, lvl, px, py, pz, qs, qv, hs, se, fx, fy, fz);
                limit = rows[k].curJ;
            }
        }
        for (int k = 0; k < cnt; k++) {
            NbRowAcc& r = rows[k];
            finishRowPair(r, n, lvl, px, py, pz, qs, qv, hs, se, fx, fy, fz);
            fx[r.i0] += r.fx0; fy[r.i0] += r.fy0; fz[r.i0] += r.fz0;
            fx[r.i1] += r.fx1; fy[r.i1] += r.fy1; fz[r.i1] += r.fz1;
            bandE += r.e0 + r.e1;
        }
    }
    return bandE;
}
#undef OMM_RELAX_X86_DYN
#undef OMM_RELAX_RESTRICT
}  // namespace detail

inline Energies energyHost(const System& S, const double* x, double* f, const std::vector<char>& restrain, const std::vector<double>& x0, double kRestraint) {
    if (S.n < 0 || S.n > INT_MAX / 3) fail("invalid atom count in energyHost");
    const int n = S.n;
    if (n > 0 && (!x || !f)) fail("null coordinate or force pointer in energyHost");
    for (const Bond& b : S.bonds) {
        if (b.i < 0 || b.i >= n || b.j < 0 || b.j >= n) fail("bond atom index out of range");
    }
    for (const Angle& a : S.angles) {
        if (a.i < 0 || a.i >= n || a.j < 0 || a.j >= n || a.l < 0 || a.l >= n) fail("angle atom index out of range");
    }
    for (const Torsion& t : S.torsions) {
        if (t.i < 0 || t.i >= n || t.j < 0 || t.j >= n || t.l < 0 || t.l >= n || t.m < 0 || t.m >= n)
            fail("torsion atom index out of range");
    }
    for (const Exception& e : S.exceptions) {
        if (e.i < 0 || e.i >= n || e.j < 0 || e.j >= n) fail("exception atom index out of range");
    }
    if (n > 1) {
        if (S.q.size() < (size_t)n || S.sig.size() < (size_t)n || S.eps.size() < (size_t)n)
            fail("nonbonded parameter arrays shorter than atom count");
        for (int i = 0; i < n; i++) {
            if (!std::isfinite(S.eps[i]) || S.eps[i] < 0.0)
                fail("negative or non-finite nonbonded epsilon in energyHost");
        }
    }
    if (restrain.size() < (size_t)n) fail("restrain mask shorter than atom count");
    for (int a = 0; a < n; a++) {
        if (restrain[a]) {
            if (x0.size() < (size_t)n * 3) fail("restraint reference coordinates shorter than 3*n");
            break;
        }
    }
    Energies E;
    if (n > 0) std::fill(f, f + (size_t)n * 3, 0.0);
    for (const Bond& b : S.bonds) {
        const double dx = x[3 * b.i] - x[3 * b.j], dy = x[3 * b.i + 1] - x[3 * b.j + 1], dz = x[3 * b.i + 2] - x[3 * b.j + 2];
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz), dr = r - b.r0;
        E.bond += 0.5 * b.k * dr * dr;
        if (!std::isfinite(r) || r > 0.0) {
            const double g = b.k * dr / r;
            f[3 * b.i] -= g * dx; f[3 * b.i + 1] -= g * dy; f[3 * b.i + 2] -= g * dz;
            f[3 * b.j] += g * dx; f[3 * b.j + 1] += g * dy; f[3 * b.j + 2] += g * dz;
        }
    }
    for (const Angle& a : S.angles) {
        const double ux = x[3 * a.i] - x[3 * a.j], uy = x[3 * a.i + 1] - x[3 * a.j + 1], uz = x[3 * a.i + 2] - x[3 * a.j + 2];
        const double vx = x[3 * a.l] - x[3 * a.j], vy = x[3 * a.l + 1] - x[3 * a.j + 1], vz = x[3 * a.l + 2] - x[3 * a.j + 2];
        const double ru2 = ux * ux + uy * uy + uz * uz, rv2 = vx * vx + vy * vy + vz * vz;
        const double ru = std::sqrt(ru2), rv = std::sqrt(rv2), rurv = ru * rv;
        if (!std::isfinite(ru2) || !std::isfinite(rv2) || !std::isfinite(rurv)) { E.angle = NAN; continue; }
        if (ru2 == 0.0 || rv2 == 0.0 || rurv == 0.0) continue;
        const double iru = 1.0 / ru, irv = 1.0 / rv, iruv = iru * irv;
        if (!std::isfinite(iruv) || !std::isfinite(iru * iru) || !std::isfinite(irv * irv)) {
            E.angle += angleTerm(x, a.i, a.j, a.l, a.th0, a.k, f);
            continue;
        }
        double c = (ux * vx + uy * vy + uz * vz) * iruv; c = std::max(-1.0, std::min(1.0, c));
        const double dth = std::acos(c) - a.th0; E.angle += 0.5 * a.k * dth * dth;
        const double s = std::max(1e-12, std::sqrt(1.0 - c * c)), g = -a.k * dth / s;   // dE/dcos
        const double c_iru2 = c * iru * iru, c_irv2 = c * irv * irv;
        const double dci0 = vx * iruv - c_iru2 * ux, dcl0 = ux * iruv - c_irv2 * vx;
        const double dci1 = vy * iruv - c_iru2 * uy, dcl1 = uy * iruv - c_irv2 * vy;
        const double dci2 = vz * iruv - c_iru2 * uz, dcl2 = uz * iruv - c_irv2 * vz;
        f[3 * a.i] -= g * dci0; f[3 * a.l] -= g * dcl0; f[3 * a.j] += g * (dci0 + dcl0);
        f[3 * a.i + 1] -= g * dci1; f[3 * a.l + 1] -= g * dcl1; f[3 * a.j + 1] += g * (dci1 + dcl1);
        f[3 * a.i + 2] -= g * dci2; f[3 * a.l + 2] -= g * dcl2; f[3 * a.j + 2] += g * (dci2 + dcl2);
    }
    for (const Torsion& t : S.torsions) {   // (GROMACS's formulation: phi the IUPAC dihedral, trans = pi)
        const double rij0 = x[3 * t.i] - x[3 * t.j], rij1 = x[3 * t.i + 1] - x[3 * t.j + 1], rij2 = x[3 * t.i + 2] - x[3 * t.j + 2];
        const double rkj0 = x[3 * t.l] - x[3 * t.j], rkj1 = x[3 * t.l + 1] - x[3 * t.j + 1], rkj2 = x[3 * t.l + 2] - x[3 * t.j + 2];
        const double rkl0 = x[3 * t.l] - x[3 * t.m], rkl1 = x[3 * t.l + 1] - x[3 * t.m + 1], rkl2 = x[3 * t.l + 2] - x[3 * t.m + 2];
        const double mv0 = rij1 * rkj2 - rij2 * rkj1, mv1 = rij2 * rkj0 - rij0 * rkj2, mv2 = rij0 * rkj1 - rij1 * rkj0;
        const double nv0 = rkj1 * rkl2 - rkj2 * rkl1, nv1 = rkj2 * rkl0 - rkj0 * rkl2, nv2 = rkj0 * rkl1 - rkj1 * rkl0;
        const double m2 = mv0 * mv0 + mv1 * mv1 + mv2 * mv2, n2 = nv0 * nv0 + nv1 * nv1 + nv2 * nv2;
        const double rkj2_val = rkj0 * rkj0 + rkj1 * rkj1 + rkj2 * rkj2, rkjn = std::sqrt(rkj2_val);
        const double mn = std::sqrt(m2 * n2);
        if (!std::isfinite(m2) || !std::isfinite(n2) || !std::isfinite(rkj2_val) || !std::isfinite(mn)) { E.torsion = NAN; continue; }
        if (m2 == 0.0 || n2 == 0.0 || rkj2_val == 0.0 || mn == 0.0) continue;
        double c = (mv0 * nv0 + mv1 * nv1 + mv2 * nv2) / mn; c = std::max(-1.0, std::min(1.0, c));
        const double signDot = rij0 * nv0 + rij1 * nv1 + rij2 * nv2;
        const double phi = (signDot < 0 ? -1.0 : 1.0) * std::acos(c);
        const double arg = t.per * phi - t.phase;
        E.torsion += t.k * (1.0 + std::cos(arg));
        const double dV = -t.k * t.per * std::sin(arg);
        const double irkj2 = 1.0 / rkj2_val;
        const double p_ = std::isfinite(irkj2) ? (rij0 * rkj0 + rij1 * rkj1 + rij2 * rkj2) * irkj2
                                               : (rij0 * rkj0 + rij1 * rkj1 + rij2 * rkj2) / rkj2_val;
        const double q_ = std::isfinite(irkj2) ? (rkl0 * rkj0 + rkl1 * rkj1 + rkl2 * rkj2) * irkj2
                                               : (rkl0 * rkj0 + rkl1 * rkj1 + rkl2 * rkj2) / rkj2_val;
        const double ci = -dV * rkjn / m2, cl = dV * rkjn / n2;
        const double fi0 = ci * mv0, fl0 = cl * nv0;
        const double fi1 = ci * mv1, fl1 = cl * nv1;
        const double fi2 = ci * mv2, fl2 = cl * nv2;
        f[3 * t.i] += fi0; f[3 * t.m] += fl0; f[3 * t.j] += -fi0 + p_ * fi0 - q_ * fl0; f[3 * t.l] += -fl0 - p_ * fi0 + q_ * fl0;
        f[3 * t.i + 1] += fi1; f[3 * t.m + 1] += fl1; f[3 * t.j + 1] += -fi1 + p_ * fi1 - q_ * fl1; f[3 * t.l + 1] += -fl1 - p_ * fi1 + q_ * fl1;
        f[3 * t.i + 2] += fi2; f[3 * t.m + 2] += fl2; f[3 * t.j + 2] += -fi2 + p_ * fi2 - q_ * fl2; f[3 * t.l + 2] += -fl2 - p_ * fi2 + q_ * fl2;
    }
    // nonbonded: all pairs, minus the excepted ones, plus the exceptions' own
    // (SoA coordinates + cached per-System constants & CSR/1-4 lists + 2D L1D-blocked SSE2/AVX2/AVX-512/NEON)
    struct NbScratch {
        int cachedN = -1;
        std::vector<double> savedQ, savedSig, savedEps;
        std::vector<Exception> savedEx;
        std::vector<double> px, py, pz, qs, hsig, seps, fx, fy, fz;
        std::vector<int> exHead, exJ, pairSplit;
        std::vector<std::pair<int, int>> exTmp;
        std::vector<Exception> ex14;
#ifdef _OPENMP
        std::vector<double> ompFx, ompFy, ompFz, ompE;
        std::vector<int> ompBandBegin;
#endif
    };
    static thread_local NbScratch sc;
    const int nPairs = n / 2;
    if (n > 1 || !S.exceptions.empty()) {
        sc.px.resize((size_t)n); sc.py.resize((size_t)n); sc.pz.resize((size_t)n);
        sc.fx.assign((size_t)n, 0.0); sc.fy.assign((size_t)n, 0.0); sc.fz.assign((size_t)n, 0.0);
        for (int i = 0; i < n; i++) { sc.px[i] = x[3 * i]; sc.py[i] = x[3 * i + 1]; sc.pz[i] = x[3 * i + 2]; }
        auto exSame = [](const std::vector<Exception>& a, const std::vector<Exception>& b) {
            if (a.size() != b.size()) return false;
            if (a.empty()) return true;
            if constexpr (sizeof(Exception) == 2 * sizeof(int) + 3 * sizeof(double)) {
                return std::memcmp(a.data(), b.data(), a.size() * sizeof(Exception)) == 0;
            } else {
                for (size_t k = 0; k < a.size(); k++) {
                    if (a[k].i != b[k].i || a[k].j != b[k].j ||
                        std::memcmp(&a[k].qq, &b[k].qq, sizeof(double)) != 0 ||
                        std::memcmp(&a[k].sig, &b[k].sig, sizeof(double)) != 0 ||
                        std::memcmp(&a[k].eps, &b[k].eps, sizeof(double)) != 0) return false;
                }
                return true;
            }
        };
        const bool cacheHit = (sc.cachedN == n) &&
            (n <= 1 || (sc.savedQ.size() == S.q.size() && sc.savedSig.size() == S.sig.size() && sc.savedEps.size() == S.eps.size() &&
                        (S.q.empty() || std::memcmp(sc.savedQ.data(), S.q.data(), S.q.size() * sizeof(double)) == 0) &&
                        (S.sig.empty() || std::memcmp(sc.savedSig.data(), S.sig.data(), S.sig.size() * sizeof(double)) == 0) &&
                        (S.eps.empty() || std::memcmp(sc.savedEps.data(), S.eps.data(), S.eps.size() * sizeof(double)) == 0))) &&
            exSame(sc.savedEx, S.exceptions);
        if (!cacheHit) {
            sc.cachedN = n;
            sc.qs.resize((size_t)n); sc.hsig.resize((size_t)n); sc.seps.resize((size_t)n);
            if (n > 1) {
                sc.savedQ = S.q; sc.savedSig = S.sig; sc.savedEps = S.eps;
                for (int i = 0; i < n; i++) {
                    sc.qs[i] = ONE_4PI_EPS0 * S.q[i];
                    sc.hsig[i] = 0.5 * S.sig[i];
                    sc.seps[i] = std::sqrt(S.eps[i]);
                }
            } else {
                sc.savedQ.clear(); sc.savedSig.clear(); sc.savedEps.clear();
            }
            sc.savedEx = S.exceptions;
            sc.exHead.assign((size_t)(n + 1), 0);
            bool sorted = true;
            int prevI = -1, prevJ = -1;
            for (const Exception& e : S.exceptions) {
                if (e.i >= e.j || e.i < prevI || (e.i == prevI && e.j <= prevJ)) { sorted = false; break; }
                prevI = e.i; prevJ = e.j;
            }
            if (sorted) {
                sc.exJ.resize(S.exceptions.size());
                for (const Exception& e : S.exceptions) sc.exHead[e.i + 1]++;
                for (int i = 0; i < n; i++) sc.exHead[i + 1] += sc.exHead[i];
                size_t pos = 0;
                for (const Exception& e : S.exceptions) sc.exJ[pos++] = e.j;
            } else {
                sc.exTmp.clear(); sc.exTmp.reserve(S.exceptions.size());
                for (const Exception& e : S.exceptions) {
                    const int a = std::min(e.i, e.j), b = std::max(e.i, e.j);
                    if (a != b) sc.exTmp.push_back({a, b});
                }
                std::sort(sc.exTmp.begin(), sc.exTmp.end());
                sc.exTmp.erase(std::unique(sc.exTmp.begin(), sc.exTmp.end()), sc.exTmp.end());
                sc.exJ.resize(sc.exTmp.size());
                for (const auto& p : sc.exTmp) sc.exHead[p.first + 1]++;
                for (int i = 0; i < n; i++) sc.exHead[i + 1] += sc.exHead[i];
                size_t pos = 0;
                for (const auto& p : sc.exTmp) sc.exJ[pos++] = p.second;
            }
            sc.pairSplit.resize((size_t)nPairs);
            for (int p = 0; p < nPairs; p++) {
                const int i0 = 2 * p, i1 = i0 + 1;
                int split = i0 + 2;
                if (sc.exHead[i0 + 1] > sc.exHead[i0]) { const int last = sc.exJ[sc.exHead[i0 + 1] - 1] + 1; if (last > split) split = last; }
                if (sc.exHead[i1 + 1] > sc.exHead[i1]) { const int last = sc.exJ[sc.exHead[i1 + 1] - 1] + 1; if (last > split) split = last; }
                if (split > n) split = n;
                sc.pairSplit[p] = split;
            }
            sc.ex14.clear();
            for (const Exception& e : S.exceptions) if (e.qq != 0 || e.eps != 0) sc.ex14.push_back(e);
        }
        const double* px = sc.px.data(); const double* py = sc.py.data(); const double* pz = sc.pz.data();
        const double* qs = sc.qs.data(); const double* qv = S.q.data();
        const double* hs = sc.hsig.data(); const double* se = sc.seps.data();
        double* fx = sc.fx.data(); double* fy = sc.fy.data(); double* fz = sc.fz.data();
        const int* exHead = sc.exHead.data(); const int* exJ = sc.exJ.data();
        const int* pairSplit = sc.pairSplit.data();
        const int simdLvl = detail::x86SimdLevel();
        auto evalPrefix = [&](int idx, int limit, double* tfx, double* tfy, double* tfz,
                              double& fxi, double& fyi, double& fzi, double& ei) {
            int lo = idx + 1;
            const int eb = exHead[idx], ee = exHead[idx + 1];
            for (int k = eb; k < ee; k++) {
                const int exj = exJ[k];
                if (exj >= limit) break;
                if (lo < exj) detail::evalNbSegment(idx, lo, exj, px, py, pz, qs, qv, hs, se, tfx, tfy, tfz, fxi, fyi, fzi, ei);
                lo = exj + 1;
            }
            if (lo < limit) detail::evalNbSegment(idx, lo, limit, px, py, pz, qs, qv, hs, se, tfx, tfy, tfz, fxi, fyi, fzi, ei);
        };
        double eNb = 0.0;
#ifdef _OPENMP
        if (n >= 512 && omp_get_max_threads() > 1) {
            constexpr int kOmpTileP = 12;
            const int nTiles = (nPairs + kOmpTileP - 1) / kOmpTileP;
            // At most one worker per tile. Worker zero already has fx/fy/fz.
            const int maxT = std::min(omp_get_max_threads(), nTiles);
            const size_t cap = (size_t)(maxT - 1) * (size_t)n;
            if (sc.ompFx.size() < cap) { sc.ompFx.resize(cap); sc.ompFy.resize(cap); sc.ompFz.resize(cap); }
            if ((int)sc.ompE.size() < maxT) sc.ompE.resize((size_t)maxT);
            if ((int)sc.ompBandBegin.size() < maxT) sc.ompBandBegin.resize((size_t)maxT);
            double* const ompFxBase = sc.ompFx.data();
            double* const ompFyBase = sc.ompFy.data();
            double* const ompFzBase = sc.ompFz.data();
            double* const ompEBase = sc.ompE.data();
            int* const ompMinAtom = sc.ompBandBegin.data();
            int actualT = 1;
            #pragma omp parallel num_threads(maxT)
            {
                const int tid = omp_get_thread_num();
                const int nT = omp_get_num_threads();
                if (nT <= 1) {
                    if (tid == 0) {
                        actualT = 1;
                        ompEBase[0] = detail::evalNbBandBlocked(0, nPairs, n, simdLvl, pairSplit, px, py, pz, qs, qv, hs, se, fx, fy, fz, evalPrefix);
                    }
                } else {
                    if (tid == 0) actualT = nT;
                    double* tfx = (tid == 0) ? fx : (ompFxBase + (size_t)(tid - 1) * (size_t)n);
                    double* tfy = (tid == 0) ? fy : (ompFyBase + (size_t)(tid - 1) * (size_t)n);
                    double* tfz = (tid == 0) ? fz : (ompFzBase + (size_t)(tid - 1) * (size_t)n);
                    int firstAtom = (tid == 0) ? 0 : n;
                    double localE = 0.0;
                    const int nGroups = (nTiles + nT - 1) / nT;
                    for (int g = 0; g < nGroups; g++) {
                        const int tile = g * nT + ((g & 1) ? (nT - 1 - tid) : tid);
                        if (tile >= nTiles) continue;
                        const int pBeg = tile * kOmpTileP;
                        const int pEnd = std::min(pBeg + kOmpTileP, nPairs);
                        if (firstAtom == n) {
                            firstAtom = std::min(n, 2 * pBeg);
                            std::fill(tfx + firstAtom, tfx + n, 0.0);
                            std::fill(tfy + firstAtom, tfy + n, 0.0);
                            std::fill(tfz + firstAtom, tfz + n, 0.0);
                        }
                        localE += detail::evalNbBandBlocked(pBeg, pEnd, n, simdLvl, pairSplit, px, py, pz, qs, qv, hs, se, tfx, tfy, tfz, evalPrefix);
                    }
                    ompMinAtom[tid] = firstAtom;
                    ompEBase[tid] = localE;
                    #pragma omp barrier
                    #pragma omp for schedule(static)
                    for (int a = 0; a < n; a++) {
                        double sx = fx[a], sy = fy[a], sz = fz[a];
                        for (int t = 1; t < nT; t++) {
                            if (ompMinAtom[t] <= a) {
                                const size_t off = (size_t)(t - 1) * (size_t)n + (size_t)a;
                                sx += ompFxBase[off]; sy += ompFyBase[off]; sz += ompFzBase[off];
                            }
                        }
                        fx[a] = sx; fy[a] = sy; fz[a] = sz;
                    }
                }
            }
            for (int t = 0; t < actualT; t++) eNb += ompEBase[t];
        } else
#endif
        {
            eNb += detail::evalNbBandBlocked(0, nPairs, n, simdLvl, pairSplit, px, py, pz, qs, qv, hs, se, fx, fy, fz, evalPrefix);
        }
        if (n & 1) {
            const int lastI = n - 1;
            double fxi = 0, fyi = 0, fzi = 0, ei = 0;
            evalPrefix(lastI, n, fx, fy, fz, fxi, fyi, fzi, ei);
            fx[lastI] += fxi; fy[lastI] += fyi; fz[lastI] += fzi;
            eNb += ei;
        }
        for (const Exception& e : sc.ex14) {
            const double dx = px[e.i] - px[e.j], dy = py[e.i] - py[e.j], dz = pz[e.i] - pz[e.j];
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (!std::isfinite(r2)) { eNb = NAN; continue; }
            if (r2 == 0.0) { if (!std::isnan(eNb)) eNb = INFINITY; continue; }
            const double ir2 = 1.0 / r2, ir = std::sqrt(ir2);
            const double sr2 = e.sig * e.sig * ir2, s6 = sr2 * sr2 * sr2, s12 = s6 * s6;
            const double coul = ONE_4PI_EPS0 * e.qq * ir;
            eNb += coul + 4.0 * e.eps * (s12 - s6);
            const double g = (coul + 24.0 * e.eps * (2.0 * s12 - s6)) * ir2;
            const double gx = g * dx, gy = g * dy, gz = g * dz;
            fx[e.i] += gx; fy[e.i] += gy; fz[e.i] += gz;
            fx[e.j] -= gx; fy[e.j] -= gy; fz[e.j] -= gz;
        }
        E.nonbonded = eNb;
        for (int a = 0; a < n; a++) {
            f[3 * a] += fx[a]; f[3 * a + 1] += fy[a]; f[3 * a + 2] += fz[a];
        }
    }
    for (int a = 0; a < n; a++) if (restrain[a]) {
        const double dx = x[3 * a] - x0[3 * a], dy = x[3 * a + 1] - x0[3 * a + 1], dz = x[3 * a + 2] - x0[3 * a + 2];
        E.restraint += 0.5 * kRestraint * (dx * dx + dy * dy + dz * dz);
        f[3 * a] -= kRestraint * dx; f[3 * a + 1] -= kRestraint * dy; f[3 * a + 2] -= kRestraint * dz;
    }
    return E;
}

}  // namespace omm_relax
