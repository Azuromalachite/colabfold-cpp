// omm's relax: AlphaFold2's amber relax (alphafold/relax: PDBFixer's cleaning, amber99sb, heavy-atom restraints, L-BFGS,
// the violation-driven outer loop) natively. This file: a structure read from PDB, its amber99sb System built from the
// generated tables (amber99sb.inc, gen_amber99sb.py: every term OpenMM's createSystem makes, given per residue), and
// a double-precision energy on the host (the reference the GPU's is held to).
#pragma once
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <unordered_map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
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

inline std::string trim(const std::string& s) { size_t a = s.find_first_not_of(' '), b = s.find_last_not_of(' '); return a == std::string::npos ? "" : s.substr(a, b - a + 1); }

// one alternate location a residue: the highest mean occupancy, ties to the first in name order (templates.h
// chosenAltLocs); the residue takes the kept conformer's name. `tags`: an entry an atom, in the structure's order
struct AltTag { std::string alt, resName; double occupancy; };
inline void keepOneAltLoc(Structure& s, const std::vector<AltTag>& tags) {
    size_t at = 0;
    for (auto& ch : s.chains) for (Residue& R : ch) {
        const size_t from = at; at += R.atoms.size();
        std::map<std::string, std::pair<double, int>> sum;
        for (size_t k = from; k < at; k++) if (!tags[k].alt.empty()) { auto& e = sum[tags[k].alt]; e.first += tags[k].occupancy; e.second++; }
        if (sum.empty()) continue;
        std::string best; double top = -INFINITY;
        for (const auto& [alt, e] : sum) if (e.first / e.second > top) { best = alt; top = e.first / e.second; }
        std::vector<Atom> kept;
        for (size_t k = from; k < at; k++) if (tags[k].alt.empty() || tags[k].alt == best) { kept.push_back(R.atoms[k - from]); if (!tags[k].alt.empty()) R.name = tags[k].resName; }
        R.atoms = std::move(kept);
    }
}

inline bool cifStartsWithCI(const std::string& s, const char* prefix) {
    size_t n = 0;
    while (prefix[n]) ++n;
    if (s.size() < n) return false;
    for (size_t i = 0; i < n; ++i)
        if (std::tolower((unsigned char)s[i]) != std::tolower((unsigned char)prefix[i])) return false;
    return true;
}

inline bool cifEqCI(const std::string& s, const char* word) {
    size_t n = 0;
    while (word[n]) ++n;
    return s.size() == n && cifStartsWithCI(s, word);
}

inline double parseFiniteNumber(const std::string& raw, const char* what) {
    std::string t = trim(raw);
    if (t.empty()) fail(std::string("missing ") + what);
    char* end = nullptr;
    errno = 0;
    double v = std::strtod(t.c_str(), &end);
    if (end == t.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v))
        fail(std::string("non-finite ") + what + ": " + t);
    return v;
}

inline bool isCifText(const std::string& text) {
    std::istringstream in(text);
    std::string l;
    while (std::getline(in, l)) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        size_t a = l.find_first_not_of(" \t");
        if (a == std::string::npos || l[a] == '#') continue;
        if (l.compare(0, 6, "ATOM  ") == 0 || l.compare(0, 6, "HETATM") == 0) return false;
        size_t b = l.find_last_not_of(" \t");
        std::string t = l.substr(a, b - a + 1);
        if (cifStartsWithCI(t, "data_")) return true;
        if (cifEqCI(t, "loop_") || (cifStartsWithCI(t, "loop_") && (t[5] == ' ' || t[5] == '\t' || t[5] == '#'))) return true;
        if (cifStartsWithCI(t, "_atom_site.")) return true;
    }
    return false;
}

inline Structure readCif(const std::string& text) {
    Structure s;
    std::istringstream in(text);
    std::string l;
    std::vector<std::string> cols, curRow;
    enum { SCAN, LOOP_COLS, LOOP_DATA } state = SCAN;
    auto colOf = [&](const char* name) -> int {
        for (size_t i = 0; i < cols.size(); ++i) if (cifEqCI(cols[i], name)) return (int)i;
        return -1;
    };
    auto isLoopStop = [](const std::string& tok, bool quoted) {
        if (quoted || tok.empty()) return false;
        return tok[0] == '_' || cifEqCI(tok, "loop_") || cifEqCI(tok, "stop_") || cifEqCI(tok, "global_") ||
               cifStartsWithCI(tok, "data_") || cifStartsWithCI(tok, "save_");
    };
    std::string lastChain = "\x01", lastRes;
    int cGroup = -1, cAtom = -1, cElem = -1, cComp = -1, cChain = -1, cSeq = -1, cIns = -1, cX = -1, cY = -1, cZ = -1, cB = -1, cModel = -1, cAlt = -1, cOcc = -1;
    std::vector<AltTag> tags;
    std::string firstModel;
    auto emitRow = [&](const std::vector<std::string>& row) {
        if (cGroup >= 0 && row[cGroup] != "ATOM" && row[cGroup] != "HETATM") return;
        if (cModel >= 0) {
            if (firstModel.empty()) firstModel = row[cModel];
            else if (row[cModel] != firstModel) return;
        }
        Atom a;
        a.name = row[cAtom];
        a.x[0] = parseFiniteNumber(row[cX], "mmCIF Cartn_x") * 0.1;
        a.x[1] = parseFiniteNumber(row[cY], "mmCIF Cartn_y") * 0.1;
        a.x[2] = parseFiniteNumber(row[cZ], "mmCIF Cartn_z") * 0.1;
        a.bfactor = (cB >= 0 && row[cB] != "." && row[cB] != "?") ? parseFiniteNumber(row[cB], "mmCIF B_iso_or_equiv") : 0.0;
        a.element = cElem >= 0 && row[cElem] != "." && row[cElem] != "?" ? row[cElem] : "";
        if (a.element.empty()) { for (char c : a.name) if (std::isalpha((unsigned char)c)) { a.element = std::string(1, c); break; } }
        const std::string chain = row[cChain];
        const std::string seq = trim(row[cSeq]);
        std::string ins = (cIns >= 0 && row[cIns] != "." && row[cIns] != "?") ? row[cIns] : " ";
        const char insCh = ins.empty() ? ' ' : ins[0];
        std::string rid;
        if (seq.size() <= 4) {
            rid.assign(4 - seq.size(), ' ');
            rid.append(seq);
            rid.push_back(insCh);
        } else if (seq.size() == 5 && insCh == ' ') {
            rid = seq;
        } else {
            rid = seq;
            if (insCh != ' ') rid.push_back(insCh);
        }
        const std::string rname = row[cComp];
        if (chain != lastChain) { s.chains.emplace_back(); lastChain = chain; lastRes = ""; }
        if (rid != lastRes) { Residue r; r.name = rname; r.chain = chain; r.id = rid; s.chains.back().push_back(r); lastRes = rid; }
        s.chains.back().back().atoms.push_back(a);
        const double occ = (cOcc >= 0 && row[cOcc] != "." && row[cOcc] != "?")
                               ? parseFiniteNumber(row[cOcc], "mmCIF occupancy")
                               : 1.0;
        tags.push_back({cAlt >= 0 && row[cAlt] != "." && row[cAlt] != "?" ? row[cAlt] : "", rname, occ});
    };
    bool done = false, inSemi = false;
    std::string semiBuf;
    auto feed = [&](const std::string& tok, bool quoted) {
        if (done) return;
        if (state == SCAN) {
            if (!quoted && cifEqCI(tok, "loop_")) { state = LOOP_COLS; cols.clear(); }
            return;
        }
        if (state == LOOP_COLS) {
            if (!quoted && !tok.empty() && tok[0] == '_') { cols.push_back(tok); return; }
            if (!quoted && cifEqCI(tok, "loop_")) { cols.clear(); return; }
            if (cols.empty() || !cifStartsWithCI(cols[0], "_atom_site.")) {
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
        }
        if (state == LOOP_DATA) {
            if (isLoopStop(tok, quoted)) {
                if (!curRow.empty()) fail("mmCIF _atom_site loop ended with an incomplete row");
                done = true;
                return;
            }
            curRow.push_back(tok);
            if (curRow.size() == cols.size()) { emitRow(curRow); curRow.clear(); }
        }
    };
    while (!done && std::getline(in, l)) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        size_t i = 0, n = l.size();
        if (inSemi) {
            if (!l.empty() && l[0] == ';') {
                inSemi = false;
                feed(semiBuf, true);
                semiBuf.clear();
                i = 1;
            } else {
                if (!semiBuf.empty()) semiBuf += '\n';
                semiBuf += l;
                continue;
            }
        } else if (!l.empty() && l[0] == ';') {
            inSemi = true;
            semiBuf = l.substr(1);
            continue;
        }
        while (!done && i < n) {
            while (i < n && (l[i] == ' ' || l[i] == '\t')) ++i;
            if (i >= n || l[i] == '#') break;
            if (l[i] == '\'' || l[i] == '"') {
                char q = l[i++];
                size_t start = i;
                while (i < n && !(l[i] == q && (i + 1 == n || l[i + 1] == ' ' || l[i + 1] == '\t'))) ++i;
                feed(l.substr(start, i - start), true);
                if (i < n) ++i;
            } else {
                size_t start = i;
                while (i < n && l[i] != ' ' && l[i] != '\t') ++i;
                feed(l.substr(start, i - start), false);
            }
        }
    }
    if (inSemi) fail("mmCIF has an unterminated semicolon text field");
    if (!done && state == LOOP_DATA && !curRow.empty())
        fail("mmCIF _atom_site loop ended with an incomplete row");
    keepOneAltLoc(s, tags);
    return s;
}

inline Structure readPdb(const std::string& text) {
    if (isCifText(text)) return readCif(text);
    Structure s; std::istringstream in(text); std::string l; std::string lastChain = "\x01", lastRes = "";
    bool seenModel = false;
    std::vector<AltTag> tags;
    while (std::getline(in, l)) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        if (l.compare(0, 6, "MODEL ") == 0 || l == "MODEL") {
            if (seenModel) throw std::runtime_error("multiple MODEL records: split the PDB before relaxation");
            seenModel = true;
        }
        if (l.compare(0, 4, "ATOM") != 0 && l.compare(0, 6, "HETATM") != 0) { if (l.compare(0, 3, "TER") == 0) lastChain = "\x01"; continue; }
        if (l.size() < 54) fail("a short ATOM record: " + l);
        Atom a; a.name = trim(l.substr(12, 4));
        for (int k = 0; k < 3; k++) a.x[k] = parseFiniteNumber(l.substr(30 + 8 * k, 8), "PDB coordinate") * 0.1;
        const std::string occRaw = l.size() > 54 ? trim(l.substr(54, std::min<size_t>(6, l.size() - 54))) : "";
        const double occ = occRaw.empty() ? 1.0 : parseFiniteNumber(occRaw, "PDB occupancy");
        const std::string bRaw = l.size() > 60 ? trim(l.substr(60, std::min<size_t>(6, l.size() - 60))) : "";
        a.bfactor = bRaw.empty() ? 0.0 : parseFiniteNumber(bRaw, "PDB B-factor");
        a.element = l.size() > 76 ? trim(l.substr(76, std::min<size_t>(2, l.size() - 76))) : "";
        if (a.element.empty()) { for (char c : a.name) if (std::isalpha((unsigned char)c)) { a.element = std::string(1, c); break; } }
        const std::string chain = l.substr(21, 1), rid = l.substr(22, 5), rname = trim(l.substr(17, 3));
        if (chain != lastChain) { s.chains.emplace_back(); lastChain = chain; lastRes = ""; }
        if (rid != lastRes) { Residue r; r.name = rname; r.chain = chain; r.id = rid; s.chains.back().push_back(r); lastRes = rid; }
        s.chains.back().back().atoms.push_back(a);
        tags.push_back({l[16] == ' ' ? "" : l.substr(16, 1), rname, occ});
    }
    keepOneAltLoc(s, tags);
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
inline int nameId(const std::string& n) { static std::unordered_map<std::string, int> ids; auto it = ids.find(n); if (it != ids.end()) return it->second; const int k = (int)ids.size(); ids[n] = k; return k; }
inline int tableClsId(const std::string& c) {
    if (c.empty()) return -1;
    static std::unordered_map<std::string, int> ids;
    auto it = ids.find(c);
    if (it != ids.end()) return it->second;
    const int k = (int)ids.size();
    ids[c] = k;
    return k;
}
inline const Tables& tables() {
    static Tables T; static bool done = false;
    if (done) return T;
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
    done = true; return T;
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
    std::vector<std::pair<long long, int>> seen;    // (pair, bonds apart): each pair at the fewest, in pair order
    seen.reserve((size_t)S.n * 24);
    auto key = [&](int a, int b) { const auto k = std::minmax(a, b); return (long long)k.first * S.n + k.second; };
    for (int i = 0; i < S.n; i++) {
        for (int j : nb[i]) seen.push_back({key(i, j), 1});
        for (int j : nb[i]) for (int l : nb[j]) if (l != i) seen.push_back({key(i, l), 2});
        for (int j : nb[i]) for (int l : nb[j]) for (int m : nb[l]) if (m != j && m != i) seen.push_back({key(i, m), 3});
    }
    std::sort(seen.begin(), seen.end());
    S.exceptions.reserve((size_t)S.n * 6);
    for (size_t q = 0; q < seen.size(); q++) {
        if (q > 0 && seen[q].first == seen[q - 1].first) continue;
        const int i = (int)(seen[q].first / S.n), j = (int)(seen[q].first % S.n), d = seen[q].second;
        if (d < 3) S.exceptions.push_back({i, j, 0, 1, 0});
        else S.exceptions.push_back({i, j, 0.833333 * S.q[i] * S.q[j], 0.5 * (S.sig[i] + S.sig[j]), 0.5 * std::sqrt(S.eps[i] * S.eps[j])});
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

// Vectorized contiguous non-excluded segment [lo, hi) for one atom i (exact IEEE-754 double precision, no errno branch).
inline void evalNbSegment(
    int i, int lo, int hi,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qs, const double* OMM_RELAX_RESTRICT qv,
    const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz,
    double& fxi, double& fyi, double& fzi, double& ei) {
    const double xi = px[i], yi = py[i], zi = pz[i];
    const double qsi = qs[i], hsi = hs[i], sei = se[i];
    int j = lo;
#if defined(__AVX2__)
    const __m256d vxi = _mm256_set1_pd(xi), vyi = _mm256_set1_pd(yi), vzi = _mm256_set1_pd(zi);
    const __m256d vqsi = _mm256_set1_pd(qsi), vhsi = _mm256_set1_pd(hsi), vsei = _mm256_set1_pd(sei);
    const __m256d vzero = _mm256_setzero_pd(), vinf = _mm256_set1_pd(INFINITY);
    const __m256d vone = _mm256_set1_pd(1.0), v2 = _mm256_set1_pd(2.0), v4 = _mm256_set1_pd(4.0), v24 = _mm256_set1_pd(24.0);
    __m256d vfxi = _mm256_setzero_pd(), vfyi = _mm256_setzero_pd(), vfzi = _mm256_setzero_pd(), vei = _mm256_setzero_pd();
    for (; j + 3 < hi; j += 4) {
        const __m256d dx = _mm256_sub_pd(vxi, _mm256_loadu_pd(px + j));
        const __m256d dy = _mm256_sub_pd(vyi, _mm256_loadu_pd(py + j));
        const __m256d dz = _mm256_sub_pd(vzi, _mm256_loadu_pd(pz + j));
        const __m256d r2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
        const __m256d ok = _mm256_and_pd(_mm256_cmp_pd(r2, vzero, _CMP_GT_OQ), _mm256_cmp_pd(r2, vinf, _CMP_LT_OQ));
        if (_mm256_movemask_pd(ok) != 0xF) {
            for (int k = 0; k < 4; k++) evalNbPairScalar(xi, yi, zi, qsi, hsi, sei, j + k, px, py, pz, qv, hs, se, fx, fy, fz, fxi, fyi, fzi, ei);
            continue;
        }
        const __m256d ir2 = _mm256_div_pd(vone, r2);
        const __m256d ir = _mm256_sqrt_pd(ir2);
        const __m256d sg = _mm256_add_pd(vhsi, _mm256_loadu_pd(hs + j));
        const __m256d ep = _mm256_mul_pd(vsei, _mm256_loadu_pd(se + j));
        const __m256d sr2 = _mm256_mul_pd(_mm256_mul_pd(sg, sg), ir2);
        const __m256d s6 = _mm256_mul_pd(_mm256_mul_pd(sr2, sr2), sr2);
        const __m256d s12 = _mm256_mul_pd(s6, s6);
        const __m256d coul = _mm256_mul_pd(_mm256_mul_pd(vqsi, _mm256_loadu_pd(qv + j)), ir);
        vei = _mm256_add_pd(vei, _mm256_add_pd(coul, _mm256_mul_pd(_mm256_mul_pd(v4, ep), _mm256_sub_pd(s12, s6))));
        const __m256d g = _mm256_mul_pd(_mm256_add_pd(coul, _mm256_mul_pd(_mm256_mul_pd(v24, ep), _mm256_sub_pd(_mm256_mul_pd(v2, s12), s6))), ir2);
        const __m256d gx = _mm256_mul_pd(g, dx), gy = _mm256_mul_pd(g, dy), gz = _mm256_mul_pd(g, dz);
        vfxi = _mm256_add_pd(vfxi, gx); vfyi = _mm256_add_pd(vfyi, gy); vfzi = _mm256_add_pd(vfzi, gz);
        _mm256_storeu_pd(fx + j, _mm256_sub_pd(_mm256_loadu_pd(fx + j), gx));
        _mm256_storeu_pd(fy + j, _mm256_sub_pd(_mm256_loadu_pd(fy + j), gy));
        _mm256_storeu_pd(fz + j, _mm256_sub_pd(_mm256_loadu_pd(fz + j), gz));
    }
    auto hsum4 = [](__m256d v) {
        double buf[4]; _mm256_storeu_pd(buf, v); return (buf[0] + buf[1]) + (buf[2] + buf[3]);
    };
    fxi += hsum4(vfxi); fyi += hsum4(vfyi); fzi += hsum4(vfzi); ei += hsum4(vei);
#elif defined(__SSE2__)
    const __m128d vxi = _mm_set1_pd(xi), vyi = _mm_set1_pd(yi), vzi = _mm_set1_pd(zi);
    const __m128d vqsi = _mm_set1_pd(qsi), vhsi = _mm_set1_pd(hsi), vsei = _mm_set1_pd(sei);
    const __m128d vzero = _mm_setzero_pd(), vinf = _mm_set1_pd(INFINITY);
    const __m128d vone = _mm_set1_pd(1.0), v2 = _mm_set1_pd(2.0), v4 = _mm_set1_pd(4.0), v24 = _mm_set1_pd(24.0);
    __m128d vfxi = _mm_setzero_pd(), vfyi = _mm_setzero_pd(), vfzi = _mm_setzero_pd(), vei = _mm_setzero_pd();
    for (; j + 1 < hi; j += 2) {
        const __m128d dx = _mm_sub_pd(vxi, _mm_loadu_pd(px + j));
        const __m128d dy = _mm_sub_pd(vyi, _mm_loadu_pd(py + j));
        const __m128d dz = _mm_sub_pd(vzi, _mm_loadu_pd(pz + j));
        const __m128d r2 = _mm_add_pd(_mm_add_pd(_mm_mul_pd(dx, dx), _mm_mul_pd(dy, dy)), _mm_mul_pd(dz, dz));
        const __m128d ok = _mm_and_pd(_mm_cmpgt_pd(r2, vzero), _mm_cmplt_pd(r2, vinf));
        if (_mm_movemask_pd(ok) != 0x3) {
            for (int k = 0; k < 2; k++) evalNbPairScalar(xi, yi, zi, qsi, hsi, sei, j + k, px, py, pz, qv, hs, se, fx, fy, fz, fxi, fyi, fzi, ei);
            continue;
        }
        const __m128d ir2 = _mm_div_pd(vone, r2);
        const __m128d ir = _mm_sqrt_pd(ir2);
        const __m128d sg = _mm_add_pd(vhsi, _mm_loadu_pd(hs + j));
        const __m128d ep = _mm_mul_pd(vsei, _mm_loadu_pd(se + j));
        const __m128d sr2 = _mm_mul_pd(_mm_mul_pd(sg, sg), ir2);
        const __m128d s6 = _mm_mul_pd(_mm_mul_pd(sr2, sr2), sr2);
        const __m128d s12 = _mm_mul_pd(s6, s6);
        const __m128d coul = _mm_mul_pd(_mm_mul_pd(vqsi, _mm_loadu_pd(qv + j)), ir);
        vei = _mm_add_pd(vei, _mm_add_pd(coul, _mm_mul_pd(_mm_mul_pd(v4, ep), _mm_sub_pd(s12, s6))));
        const __m128d g = _mm_mul_pd(_mm_add_pd(coul, _mm_mul_pd(_mm_mul_pd(v24, ep), _mm_sub_pd(_mm_mul_pd(v2, s12), s6))), ir2);
        const __m128d gx = _mm_mul_pd(g, dx), gy = _mm_mul_pd(g, dy), gz = _mm_mul_pd(g, dz);
        vfxi = _mm_add_pd(vfxi, gx); vfyi = _mm_add_pd(vfyi, gy); vfzi = _mm_add_pd(vfzi, gz);
        _mm_storeu_pd(fx + j, _mm_sub_pd(_mm_loadu_pd(fx + j), gx));
        _mm_storeu_pd(fy + j, _mm_sub_pd(_mm_loadu_pd(fy + j), gy));
        _mm_storeu_pd(fz + j, _mm_sub_pd(_mm_loadu_pd(fz + j), gz));
    }
    auto hsum2 = [](__m128d v) {
        double buf[2]; _mm_storeu_pd(buf, v); return buf[0] + buf[1];
    };
    fxi += hsum2(vfxi); fyi += hsum2(vfyi); fzi += hsum2(vfzi); ei += hsum2(vei);
#endif
    for (; j < hi; j++) evalNbPairScalar(xi, yi, zi, qsi, hsi, sei, j, px, py, pz, qv, hs, se, fx, fy, fz, fxi, fyi, fzi, ei);
}

// 2-way i-tiled vectorized non-excluded tail [lo, hi) for atoms (i0, i1): halves j-loads and j-force store traffic.
inline void evalNbTail2(
    int i0, int i1, int lo, int hi,
    const double* OMM_RELAX_RESTRICT px, const double* OMM_RELAX_RESTRICT py, const double* OMM_RELAX_RESTRICT pz,
    const double* OMM_RELAX_RESTRICT qs, const double* OMM_RELAX_RESTRICT qv,
    const double* OMM_RELAX_RESTRICT hs, const double* OMM_RELAX_RESTRICT se,
    double* OMM_RELAX_RESTRICT fx, double* OMM_RELAX_RESTRICT fy, double* OMM_RELAX_RESTRICT fz,
    double& outFx0, double& outFy0, double& outFz0, double& outE0,
    double& outFx1, double& outFy1, double& outFz1, double& outE1) {
    // Keep both rows in local accumulators. Start with the prefix sums to preserve addition order.
    double fx0 = outFx0, fy0 = outFy0, fz0 = outFz0, e0 = outE0;
    double fx1 = outFx1, fy1 = outFy1, fz1 = outFz1, e1 = outE1;
    const double x0 = px[i0], y0 = py[i0], z0 = pz[i0], qs0 = qs[i0], hs0 = hs[i0], se0 = se[i0];
    const double x1 = px[i1], y1 = py[i1], z1 = pz[i1], qs1 = qs[i1], hs1 = hs[i1], se1 = se[i1];
    int j = lo;
#if defined(__AVX2__)
    const __m256d vx0 = _mm256_set1_pd(x0), vy0 = _mm256_set1_pd(y0), vz0 = _mm256_set1_pd(z0);
    const __m256d vqs0 = _mm256_set1_pd(qs0), vhs0 = _mm256_set1_pd(hs0), vse0 = _mm256_set1_pd(se0);
    const __m256d vx1 = _mm256_set1_pd(x1), vy1 = _mm256_set1_pd(y1), vz1 = _mm256_set1_pd(z1);
    const __m256d vqs1 = _mm256_set1_pd(qs1), vhs1 = _mm256_set1_pd(hs1), vse1 = _mm256_set1_pd(se1);
    const __m256d vzero = _mm256_setzero_pd(), vinf = _mm256_set1_pd(INFINITY);
    const __m256d vone = _mm256_set1_pd(1.0), v2 = _mm256_set1_pd(2.0), v4 = _mm256_set1_pd(4.0), v24 = _mm256_set1_pd(24.0);
    __m256d vfx0 = _mm256_setzero_pd(), vfy0 = _mm256_setzero_pd(), vfz0 = _mm256_setzero_pd(), ve0 = _mm256_setzero_pd();
    __m256d vfx1 = _mm256_setzero_pd(), vfy1 = _mm256_setzero_pd(), vfz1 = _mm256_setzero_pd(), ve1 = _mm256_setzero_pd();
    for (; j + 3 < hi; j += 4) {
        const __m256d xj = _mm256_loadu_pd(px + j), yj = _mm256_loadu_pd(py + j), zj = _mm256_loadu_pd(pz + j);
        const __m256d dx0 = _mm256_sub_pd(vx0, xj), dy0 = _mm256_sub_pd(vy0, yj), dz0 = _mm256_sub_pd(vz0, zj);
        const __m256d r2_0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx0, dx0), _mm256_mul_pd(dy0, dy0)), _mm256_mul_pd(dz0, dz0));
        const __m256d ok0 = _mm256_and_pd(_mm256_cmp_pd(r2_0, vzero, _CMP_GT_OQ), _mm256_cmp_pd(r2_0, vinf, _CMP_LT_OQ));
        const __m256d dx1 = _mm256_sub_pd(vx1, xj), dy1 = _mm256_sub_pd(vy1, yj), dz1 = _mm256_sub_pd(vz1, zj);
        const __m256d r2_1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx1, dx1), _mm256_mul_pd(dy1, dy1)), _mm256_mul_pd(dz1, dz1));
        const __m256d ok1 = _mm256_and_pd(_mm256_cmp_pd(r2_1, vzero, _CMP_GT_OQ), _mm256_cmp_pd(r2_1, vinf, _CMP_LT_OQ));
        if (_mm256_movemask_pd(_mm256_and_pd(ok0, ok1)) != 0xF) {
            for (int k = 0; k < 4; k++) {
                evalNbPairScalar(x0, y0, z0, qs0, hs0, se0, j + k, px, py, pz, qv, hs, se, fx, fy, fz, fx0, fy0, fz0, e0);
                evalNbPairScalar(x1, y1, z1, qs1, hs1, se1, j + k, px, py, pz, qv, hs, se, fx, fy, fz, fx1, fy1, fz1, e1);
            }
            continue;
        }
        const __m256d qj = _mm256_loadu_pd(qv + j), hsj = _mm256_loadu_pd(hs + j), sej = _mm256_loadu_pd(se + j);
        // i0
        const __m256d ir2_0 = _mm256_div_pd(vone, r2_0), ir_0 = _mm256_sqrt_pd(ir2_0);
        const __m256d sg0 = _mm256_add_pd(vhs0, hsj), ep0 = _mm256_mul_pd(vse0, sej);
        const __m256d sr2_0 = _mm256_mul_pd(_mm256_mul_pd(sg0, sg0), ir2_0);
        const __m256d s6_0 = _mm256_mul_pd(_mm256_mul_pd(sr2_0, sr2_0), sr2_0), s12_0 = _mm256_mul_pd(s6_0, s6_0);
        const __m256d c0 = _mm256_mul_pd(_mm256_mul_pd(vqs0, qj), ir_0);
        ve0 = _mm256_add_pd(ve0, _mm256_add_pd(c0, _mm256_mul_pd(_mm256_mul_pd(v4, ep0), _mm256_sub_pd(s12_0, s6_0))));
        const __m256d g0 = _mm256_mul_pd(_mm256_add_pd(c0, _mm256_mul_pd(_mm256_mul_pd(v24, ep0), _mm256_sub_pd(_mm256_mul_pd(v2, s12_0), s6_0))), ir2_0);
        const __m256d gx0 = _mm256_mul_pd(g0, dx0), gy0 = _mm256_mul_pd(g0, dy0), gz0 = _mm256_mul_pd(g0, dz0);
        vfx0 = _mm256_add_pd(vfx0, gx0); vfy0 = _mm256_add_pd(vfy0, gy0); vfz0 = _mm256_add_pd(vfz0, gz0);
        // i1
        const __m256d ir2_1 = _mm256_div_pd(vone, r2_1), ir_1 = _mm256_sqrt_pd(ir2_1);
        const __m256d sg1 = _mm256_add_pd(vhs1, hsj), ep1 = _mm256_mul_pd(vse1, sej);
        const __m256d sr2_1 = _mm256_mul_pd(_mm256_mul_pd(sg1, sg1), ir2_1);
        const __m256d s6_1 = _mm256_mul_pd(_mm256_mul_pd(sr2_1, sr2_1), sr2_1), s12_1 = _mm256_mul_pd(s6_1, s6_1);
        const __m256d c1 = _mm256_mul_pd(_mm256_mul_pd(vqs1, qj), ir_1);
        ve1 = _mm256_add_pd(ve1, _mm256_add_pd(c1, _mm256_mul_pd(_mm256_mul_pd(v4, ep1), _mm256_sub_pd(s12_1, s6_1))));
        const __m256d g1 = _mm256_mul_pd(_mm256_add_pd(c1, _mm256_mul_pd(_mm256_mul_pd(v24, ep1), _mm256_sub_pd(_mm256_mul_pd(v2, s12_1), s6_1))), ir2_1);
        const __m256d gx1 = _mm256_mul_pd(g1, dx1), gy1 = _mm256_mul_pd(g1, dy1), gz1 = _mm256_mul_pd(g1, dz1);
        vfx1 = _mm256_add_pd(vfx1, gx1); vfy1 = _mm256_add_pd(vfy1, gy1); vfz1 = _mm256_add_pd(vfz1, gz1);
        _mm256_storeu_pd(fx + j, _mm256_sub_pd(_mm256_loadu_pd(fx + j), _mm256_add_pd(gx0, gx1)));
        _mm256_storeu_pd(fy + j, _mm256_sub_pd(_mm256_loadu_pd(fy + j), _mm256_add_pd(gy0, gy1)));
        _mm256_storeu_pd(fz + j, _mm256_sub_pd(_mm256_loadu_pd(fz + j), _mm256_add_pd(gz0, gz1)));
    }
    auto hsum4 = [](__m256d v) { double buf[4]; _mm256_storeu_pd(buf, v); return (buf[0] + buf[1]) + (buf[2] + buf[3]); };
    fx0 += hsum4(vfx0); fy0 += hsum4(vfy0); fz0 += hsum4(vfz0); e0 += hsum4(ve0);
    fx1 += hsum4(vfx1); fy1 += hsum4(vfy1); fz1 += hsum4(vfz1); e1 += hsum4(ve1);
#elif defined(__SSE2__)
    const __m128d vx0 = _mm_set1_pd(x0), vy0 = _mm_set1_pd(y0), vz0 = _mm_set1_pd(z0);
    const __m128d vqs0 = _mm_set1_pd(qs0), vhs0 = _mm_set1_pd(hs0), vse0 = _mm_set1_pd(se0);
    const __m128d vx1 = _mm_set1_pd(x1), vy1 = _mm_set1_pd(y1), vz1 = _mm_set1_pd(z1);
    const __m128d vqs1 = _mm_set1_pd(qs1), vhs1 = _mm_set1_pd(hs1), vse1 = _mm_set1_pd(se1);
    const __m128d vzero = _mm_setzero_pd(), vinf = _mm_set1_pd(INFINITY);
    const __m128d vone = _mm_set1_pd(1.0), v2 = _mm_set1_pd(2.0), v4 = _mm_set1_pd(4.0), v24 = _mm_set1_pd(24.0);
    __m128d vfx0 = _mm_setzero_pd(), vfy0 = _mm_setzero_pd(), vfz0 = _mm_setzero_pd(), ve0 = _mm_setzero_pd();
    __m128d vfx1 = _mm_setzero_pd(), vfy1 = _mm_setzero_pd(), vfz1 = _mm_setzero_pd(), ve1 = _mm_setzero_pd();
    for (; j + 1 < hi; j += 2) {
        const __m128d xj = _mm_loadu_pd(px + j), yj = _mm_loadu_pd(py + j), zj = _mm_loadu_pd(pz + j);
        const __m128d dx0 = _mm_sub_pd(vx0, xj), dy0 = _mm_sub_pd(vy0, yj), dz0 = _mm_sub_pd(vz0, zj);
        const __m128d r2_0 = _mm_add_pd(_mm_add_pd(_mm_mul_pd(dx0, dx0), _mm_mul_pd(dy0, dy0)), _mm_mul_pd(dz0, dz0));
        const __m128d ok0 = _mm_and_pd(_mm_cmpgt_pd(r2_0, vzero), _mm_cmplt_pd(r2_0, vinf));
        const __m128d dx1 = _mm_sub_pd(vx1, xj), dy1 = _mm_sub_pd(vy1, yj), dz1 = _mm_sub_pd(vz1, zj);
        const __m128d r2_1 = _mm_add_pd(_mm_add_pd(_mm_mul_pd(dx1, dx1), _mm_mul_pd(dy1, dy1)), _mm_mul_pd(dz1, dz1));
        const __m128d ok1 = _mm_and_pd(_mm_cmpgt_pd(r2_1, vzero), _mm_cmplt_pd(r2_1, vinf));
        if (_mm_movemask_pd(_mm_and_pd(ok0, ok1)) != 0x3) {
            for (int k = 0; k < 2; k++) {
                evalNbPairScalar(x0, y0, z0, qs0, hs0, se0, j + k, px, py, pz, qv, hs, se, fx, fy, fz, fx0, fy0, fz0, e0);
                evalNbPairScalar(x1, y1, z1, qs1, hs1, se1, j + k, px, py, pz, qv, hs, se, fx, fy, fz, fx1, fy1, fz1, e1);
            }
            continue;
        }
        const __m128d qj = _mm_loadu_pd(qv + j), hsj = _mm_loadu_pd(hs + j), sej = _mm_loadu_pd(se + j);
        // i0
        const __m128d ir2_0 = _mm_div_pd(vone, r2_0), ir_0 = _mm_sqrt_pd(ir2_0);
        const __m128d sg0 = _mm_add_pd(vhs0, hsj), ep0 = _mm_mul_pd(vse0, sej);
        const __m128d sr2_0 = _mm_mul_pd(_mm_mul_pd(sg0, sg0), ir2_0);
        const __m128d s6_0 = _mm_mul_pd(_mm_mul_pd(sr2_0, sr2_0), sr2_0), s12_0 = _mm_mul_pd(s6_0, s6_0);
        const __m128d c0 = _mm_mul_pd(_mm_mul_pd(vqs0, qj), ir_0);
        ve0 = _mm_add_pd(ve0, _mm_add_pd(c0, _mm_mul_pd(_mm_mul_pd(v4, ep0), _mm_sub_pd(s12_0, s6_0))));
        const __m128d g0 = _mm_mul_pd(_mm_add_pd(c0, _mm_mul_pd(_mm_mul_pd(v24, ep0), _mm_sub_pd(_mm_mul_pd(v2, s12_0), s6_0))), ir2_0);
        const __m128d gx0 = _mm_mul_pd(g0, dx0), gy0 = _mm_mul_pd(g0, dy0), gz0 = _mm_mul_pd(g0, dz0);
        vfx0 = _mm_add_pd(vfx0, gx0); vfy0 = _mm_add_pd(vfy0, gy0); vfz0 = _mm_add_pd(vfz0, gz0);
        // i1
        const __m128d ir2_1 = _mm_div_pd(vone, r2_1), ir_1 = _mm_sqrt_pd(ir2_1);
        const __m128d sg1 = _mm_add_pd(vhs1, hsj), ep1 = _mm_mul_pd(vse1, sej);
        const __m128d sr2_1 = _mm_mul_pd(_mm_mul_pd(sg1, sg1), ir2_1);
        const __m128d s6_1 = _mm_mul_pd(_mm_mul_pd(sr2_1, sr2_1), sr2_1), s12_1 = _mm_mul_pd(s6_1, s6_1);
        const __m128d c1 = _mm_mul_pd(_mm_mul_pd(vqs1, qj), ir_1);
        ve1 = _mm_add_pd(ve1, _mm_add_pd(c1, _mm_mul_pd(_mm_mul_pd(v4, ep1), _mm_sub_pd(s12_1, s6_1))));
        const __m128d g1 = _mm_mul_pd(_mm_add_pd(c1, _mm_mul_pd(_mm_mul_pd(v24, ep1), _mm_sub_pd(_mm_mul_pd(v2, s12_1), s6_1))), ir2_1);
        const __m128d gx1 = _mm_mul_pd(g1, dx1), gy1 = _mm_mul_pd(g1, dy1), gz1 = _mm_mul_pd(g1, dz1);
        vfx1 = _mm_add_pd(vfx1, gx1); vfy1 = _mm_add_pd(vfy1, gy1); vfz1 = _mm_add_pd(vfz1, gz1);
        _mm_storeu_pd(fx + j, _mm_sub_pd(_mm_loadu_pd(fx + j), _mm_add_pd(gx0, gx1)));
        _mm_storeu_pd(fy + j, _mm_sub_pd(_mm_loadu_pd(fy + j), _mm_add_pd(gy0, gy1)));
        _mm_storeu_pd(fz + j, _mm_sub_pd(_mm_loadu_pd(fz + j), _mm_add_pd(gz0, gz1)));
    }
    auto hsum2 = [](__m128d v) { double buf[2]; _mm_storeu_pd(buf, v); return buf[0] + buf[1]; };
    fx0 += hsum2(vfx0); fy0 += hsum2(vfy0); fz0 += hsum2(vfz0); e0 += hsum2(ve0);
    fx1 += hsum2(vfx1); fy1 += hsum2(vfy1); fz1 += hsum2(vfz1); e1 += hsum2(ve1);
#endif
    for (; j < hi; j++) {
        evalNbPairScalar(x0, y0, z0, qs0, hs0, se0, j, px, py, pz, qv, hs, se, fx, fy, fz, fx0, fy0, fz0, e0);
        evalNbPairScalar(x1, y1, z1, qs1, hs1, se1, j, px, py, pz, qv, hs, se, fx, fy, fz, fx1, fy1, fz1, e1);
    }
    outFx0 = fx0; outFy0 = fy0; outFz0 = fz0; outE0 = e0;
    outFx1 = fx1; outFy1 = fy1; outFz1 = fz1; outE1 = e1;
}
#undef OMM_RELAX_RESTRICT
}  // namespace detail

inline Energies energyHost(const System& S, const double* x, double* f, const std::vector<char>& restrain, const std::vector<double>& x0, double kRestraint) {
    Energies E; std::fill(f, f + 3 * S.n, 0.0);
    const int n = S.n;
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
        const double p_ = (rij0 * rkj0 + rij1 * rkj1 + rij2 * rkj2) * irkj2;
        const double q_ = (rkl0 * rkj0 + rkl1 * rkj1 + rkl2 * rkj2) * irkj2;
        const double ci = -dV * rkjn / m2, cl = dV * rkjn / n2;
        const double fi0 = ci * mv0, fl0 = cl * nv0;
        const double fi1 = ci * mv1, fl1 = cl * nv1;
        const double fi2 = ci * mv2, fl2 = cl * nv2;
        f[3 * t.i] += fi0; f[3 * t.m] += fl0; f[3 * t.j] += -fi0 + p_ * fi0 - q_ * fl0; f[3 * t.l] += -fl0 - p_ * fi0 + q_ * fl0;
        f[3 * t.i + 1] += fi1; f[3 * t.m + 1] += fl1; f[3 * t.j + 1] += -fi1 + p_ * fi1 - q_ * fl1; f[3 * t.l + 1] += -fl1 - p_ * fi1 + q_ * fl1;
        f[3 * t.i + 2] += fi2; f[3 * t.m + 2] += fl2; f[3 * t.j + 2] += -fi2 + p_ * fi2 - q_ * fl2; f[3 * t.l + 2] += -fl2 - p_ * fi2 + q_ * fl2;
    }
    // nonbonded: all pairs, minus the excepted ones, plus the exceptions' own
    // (SoA coordinates + precomputed per-atom constants + CSR exception segments + SSE2/AVX2 2-way i-tiling)
    struct NbScratch {
        std::vector<double> px, py, pz, qs, hsig, seps, fx, fy, fz;
        std::vector<int> exHead, exJ;
        std::vector<std::pair<int, int>> exTmp;
    };
    static thread_local NbScratch sc;
    sc.px.resize((size_t)n); sc.py.resize((size_t)n); sc.pz.resize((size_t)n);
    sc.qs.resize((size_t)n); sc.hsig.resize((size_t)n); sc.seps.resize((size_t)n);
    sc.fx.assign((size_t)n, 0.0); sc.fy.assign((size_t)n, 0.0); sc.fz.assign((size_t)n, 0.0);
    // A lone restrained particle has no pairs and needs no nonbonded parameters.
    if (n > 1) for (int i = 0; i < n; i++) {
        sc.px[i] = x[3 * i]; sc.py[i] = x[3 * i + 1]; sc.pz[i] = x[3 * i + 2];
        sc.qs[i] = ONE_4PI_EPS0 * S.q[i];
        sc.hsig[i] = 0.5 * S.sig[i];
        sc.seps[i] = std::sqrt(S.eps[i]);
    }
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
    const double* px = sc.px.data(); const double* py = sc.py.data(); const double* pz = sc.pz.data();
    const double* qs = sc.qs.data(); const double* qv = S.q.data();
    const double* hs = sc.hsig.data(); const double* se = sc.seps.data();
    double* fx = sc.fx.data(); double* fy = sc.fy.data(); double* fz = sc.fz.data();
    const int* exHead = sc.exHead.data(); const int* exJ = sc.exJ.data();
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
    const int nPairs = n / 2;
#ifdef _OPENMP
    if (n >= 512 && omp_get_max_threads() > 1) {
        const int nThreads = omp_get_max_threads();
        std::vector<std::vector<double>> lfx((size_t)nThreads), lfy((size_t)nThreads), lfz((size_t)nThreads);
        std::vector<double> le((size_t)nThreads, 0.0);
        #pragma omp parallel num_threads(nThreads)
        {
            const int tid = omp_get_thread_num();
            lfx[tid].assign((size_t)n, 0.0); lfy[tid].assign((size_t)n, 0.0); lfz[tid].assign((size_t)n, 0.0);
            double* tfx = lfx[tid].data(); double* tfy = lfy[tid].data(); double* tfz = lfz[tid].data();
            double localE = 0.0;
            #pragma omp for schedule(dynamic, 16)
            for (int p = 0; p < nPairs; p++) {
                const int i0 = 2 * p, i1 = i0 + 1;
                int split = i0 + 2;
                if (exHead[i0 + 1] > exHead[i0]) { const int last = exJ[exHead[i0 + 1] - 1] + 1; if (last > split) split = last; }
                if (exHead[i1 + 1] > exHead[i1]) { const int last = exJ[exHead[i1 + 1] - 1] + 1; if (last > split) split = last; }
                if (split > n) split = n;
                double fx0 = 0, fy0 = 0, fz0 = 0, e0 = 0, fx1 = 0, fy1 = 0, fz1 = 0, e1 = 0;
                evalPrefix(i0, split, tfx, tfy, tfz, fx0, fy0, fz0, e0);
                evalPrefix(i1, split, tfx, tfy, tfz, fx1, fy1, fz1, e1);
                if (split < n) detail::evalNbTail2(i0, i1, split, n, px, py, pz, qs, qv, hs, se, tfx, tfy, tfz, fx0, fy0, fz0, e0, fx1, fy1, fz1, e1);
                tfx[i0] += fx0; tfy[i0] += fy0; tfz[i0] += fz0;
                tfx[i1] += fx1; tfy[i1] += fy1; tfz[i1] += fz1;
                localE += e0 + e1;
            }
            le[tid] = localE;
        }
        for (int t = 0; t < nThreads; t++) {
            if (lfx[t].empty()) continue;
            eNb += le[t];
            for (int a = 0; a < n; a++) { fx[a] += lfx[t][a]; fy[a] += lfy[t][a]; fz[a] += lfz[t][a]; }
        }
    } else
#endif
    {
        for (int p = 0; p < nPairs; p++) {
            const int i0 = 2 * p, i1 = i0 + 1;
            int split = i0 + 2;
            if (exHead[i0 + 1] > exHead[i0]) { const int last = exJ[exHead[i0 + 1] - 1] + 1; if (last > split) split = last; }
            if (exHead[i1 + 1] > exHead[i1]) { const int last = exJ[exHead[i1 + 1] - 1] + 1; if (last > split) split = last; }
            if (split > n) split = n;
            double fx0 = 0, fy0 = 0, fz0 = 0, e0 = 0, fx1 = 0, fy1 = 0, fz1 = 0, e1 = 0;
            evalPrefix(i0, split, fx, fy, fz, fx0, fy0, fz0, e0);
            evalPrefix(i1, split, fx, fy, fz, fx1, fy1, fz1, e1);
            if (split < n) detail::evalNbTail2(i0, i1, split, n, px, py, pz, qs, qv, hs, se, fx, fy, fz, fx0, fy0, fz0, e0, fx1, fy1, fz1, e1);
            fx[i0] += fx0; fy[i0] += fy0; fz[i0] += fz0;
            fx[i1] += fx1; fy[i1] += fy1; fz[i1] += fz1;
            eNb += e0 + e1;
        }
    }
    if (n & 1) {
        const int lastI = n - 1;
        double fxi = 0, fyi = 0, fzi = 0, ei = 0;
        evalPrefix(lastI, n, fx, fy, fz, fxi, fyi, fzi, ei);
        fx[lastI] += fxi; fy[lastI] += fyi; fz[lastI] += fzi;
        eNb += ei;
    }
    for (const Exception& e : S.exceptions) if (e.qq != 0 || e.eps != 0) {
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
    for (int a = 0; a < n; a++) if (restrain[a]) {
        const double dx = x[3 * a] - x0[3 * a], dy = x[3 * a + 1] - x0[3 * a + 1], dz = x[3 * a + 2] - x0[3 * a + 2];
        E.restraint += 0.5 * kRestraint * (dx * dx + dy * dy + dz * dz);
        f[3 * a] -= kRestraint * dx; f[3 * a + 1] -= kRestraint * dy; f[3 * a + 2] -= kRestraint * dz;
    }
    return E;
}

}  // namespace omm_relax
