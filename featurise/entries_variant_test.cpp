// Compile-time encapsulation, invariant, and SSOT parity tests for featurise/entries.h.
#include "entries.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

// SFINAE probes proving legacy public storage fields on Entries::E and RawWords internals are unreachable.
template <class T, class = void> struct HasWordsMember : std::false_type {};
template <class T> struct HasWordsMember<T, std::void_t<decltype(std::declval<const T&>().words)>> : std::true_type {};

template <class T, class = void> struct HasFMember : std::false_type {};
template <class T> struct HasFMember<T, std::void_t<decltype(std::declval<const T&>().f)>> : std::true_type {};

template <class T, class = void> struct HasNMember : std::false_type {};
template <class T> struct HasNMember<T, std::void_t<decltype(std::declval<const T&>().n)>> : std::true_type {};

template <class T, class = void> struct HasRawMember : std::false_type {};
template <class T> struct HasRawMember<T, std::void_t<decltype(std::declval<const T&>().raw)>> : std::true_type {};

template <class T, class = void> struct HasPtrMember : std::false_type {};
template <class T> struct HasPtrMember<T, std::void_t<decltype(std::declval<const T&>().ptr)>> : std::true_type {};

template <class T, class = void> struct HasAllocKindMember : std::false_type {};
template <class T> struct HasAllocKindMember<T, std::void_t<decltype(std::declval<const T&>().allocKind)>> : std::true_type {};

#ifndef _GLIBCXX_DEBUG
static_assert(sizeof(lf::Entries::E) <= 112, "Entries::E must stay compact (<= 112 bytes)");
#else
static_assert(sizeof(lf::Entries::E) <= 160, "Entries::E must stay compact under _GLIBCXX_DEBUG (<= 160 bytes)");
#endif
static_assert(std::is_nothrow_move_constructible_v<lf::Entries::E>, "Entries::E must be nothrow move-constructible");
static_assert(std::is_nothrow_move_assignable_v<lf::Entries::E>, "Entries::E must be nothrow move-assignable");
static_assert(!std::is_default_constructible_v<lf::Entries::E>, "Entries::E cannot be default-constructed directly");
static_assert(!HasWordsMember<lf::Entries::E>::value, "Entries::E::words must not exist");
static_assert(!HasFMember<lf::Entries::E>::value, "Entries::E::f must not exist");
static_assert(!HasNMember<lf::Entries::E>::value, "Entries::E::n must not exist");
static_assert(!HasRawMember<lf::Entries::E>::value, "Entries::E::raw must not exist");
static_assert(!HasPtrMember<lf::RawWords>::value, "RawWords::ptr must be private");
static_assert(!HasAllocKindMember<lf::RawWords>::value, "RawWords::allocKind must be private");

std::string readAll(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  assert(in.good());
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

bool entriesByteEqual(const lf::Entries& a, const lf::Entries& b) {
  if (a.list.size() != b.list.size() || a.words() != b.words()) return false;
  for (size_t i = 0; i < a.list.size(); ++i) {
    const auto& x = a.list[i];
    const auto& y = b.list[i];
    if (x.kind != y.kind || x.name != y.name || x.value != y.value || x.size() != y.size()) return false;
    if (x.size() > 0 && std::memcmp(x.data(), y.data(), x.bytes()) != 0) return false;
  }
  return true;
}

lf::Batch makeFullBatch(bool msaPairedBits) {
  lf::Batch b{};
  const int tokens = 6;
  const int seqs = 4;
  b.tokens = tokens;
  b.dense = 12;
  b.subsets = 2;
  b.atomCount = 18;
  b.sequences = seqs;
  b.pairedRows = 2;
  b.keys = 32;
  b.hasBonds = true;
  b.msaPairedBits = msaPairedBits;
  b.numMsa = 128;
  b.chainLengths = {3.0f, 3.0f};
  b.aatype = {0, 1, 2, 3, 4, 5};
  b.profile.assign((size_t)tokens * 32, 0.25f);
  b.deletionMean.assign((size_t)tokens, 0.5f);
  const size_t cells = (size_t)seqs * (size_t)tokens;
  b.msa.resize(cells);
  b.deletionMatrix.resize(cells);
  b.msaMask.resize(cells);
  for (size_t k = 0; k < cells; ++k) {
    b.msa[k] = static_cast<int8_t>(k % 21);
    b.deletionMatrix[k] = static_cast<uint8_t>((k * 3) % 17);
    b.msaMask[k] = (k % 4 != 0) ? 1 : 0;
  }
  b.residueIndex = {1, 2, 3, 1, 2, 3};
  b.tokenIndex = {0, 1, 2, 3, 4, 5};
  b.asymId = {1, 1, 1, 2, 2, 2};
  b.entityId = {1, 1, 1, 2, 2, 2};
  b.symId = {1, 1, 1, 1, 1, 1};
  b.seqMask.assign((size_t)tokens, 1.0f);
  b.refPos.assign((size_t)b.atomCount * 3, 1.25f);
  b.refMask.assign((size_t)b.atomCount, 1.0f);
  b.refElement.assign((size_t)b.atomCount, 6);
  b.refCharge.assign((size_t)b.atomCount, -0.5f);
  b.refAtomNameChars.assign((size_t)b.atomCount * 4, 67);
  b.refSpaceUid.assign((size_t)b.atomCount, 1);
  b.displayAtomNameChars.assign((size_t)b.atomCount * 4, 67);
  b.predDenseAtomMask.assign((size_t)b.dense, 1.0f);
  b.bondMatrix.assign((size_t)tokens * tokens, 0.0f);
  b.bondMatrix[1] = 1.0f;
  b.bondOrderMatrix.assign((size_t)tokens * tokens, 1.0f);
  b.declaredBondMatrix.assign((size_t)tokens * tokens, 0.5f);
  b.contactConditioning = {1.0f, 0.0f};
  b.contactThreshold = {8.0f, 10.0f};
  b.forcePairs = {0.0f, 1.0f};
  b.forcePairThreshold = {6.0f};
  b.forcePairGroup = {1.0f};
  b.forcePairNegation = {0.0f};
#if LF_PHYS_GUIDE
  b.connectedPairs = {0.0f, 1.0f};
  b.chiralIndex = {0.0f, 1.0f, 2.0f, 3.0f};
  b.chiralOrient = {1.0f};
  b.stereoIndex = {1.0f, 2.0f, 3.0f, 4.0f};
  b.stereoOrient = {-1.0f};
  b.vdwRadius = {1.7f, 1.55f};
  b.guidanceModel = {1.0f};
  b.pairwiseIndex = {0.0f, 1.0f};
  b.pairwiseLower = {1.2f};
  b.pairwiseUpper = {1.6f};
  b.pairwiseIsBond = {1.0f};
  b.pairwiseIsAngle = {0.0f};
#endif
  b.contactState = {2.0f};
  b.tokenDistanceRestraint = {5.5f};
  b.tokenPairPocketRestraint = {1.0f};

  lf::LigandSpan lig{};
  lig.from = 3;
  lig.count = 1;
  lig.bonds.push_back(lf::CompBond{0, 1, 2});
  b.ligandSpans.push_back(lig);

  lf::ModifiedSpan mod{};
  mod.from = 4;
  mod.count = 1;
  mod.residue = 4;
  mod.oneToken = true;
  mod.standard = true;
  lf::CompAtom atom{};
  atom.element = 6;
  atom.charge = 0;
  atom.leaving = false;
  atom.x = 1.0;
  atom.y = 2.0;
  atom.z = 3.0;
  atom.componentSlot = 0;
  mod.atoms.push_back(atom);
  b.modifiedSpans.push_back(mod);

  b.residueOfToken = {0, 1, 2, 3, 4, 5};
  b.chainOfResidue = {0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
  b.isDna = {0, 0, 0, 0, 0, 0};
  b.isRna = {0, 0, 0, 0, 0, 0};
  b.isLigand = {0, 0, 0, 1, 0, 0};
  b.isModified = {0, 0, 0, 0, 1, 0};
  auto mkGather = [](int n) {
    lf::Gather g;
    g.indices.assign((size_t)n, 2);
    g.mask.assign((size_t)n, 1.0f);
    g.count = n;
    return g;
  };
  b.tokenAtomsToQueries = mkGather(4);
  b.queriesToKeys = mkGather(4);
  b.queriesToTokenAtoms = mkGather(4);
  b.tokensToQueries = mkGather(4);
  b.tokensToKeys = mkGather(4);
  b.tokenAtomsToPseudoBeta = mkGather(4);
  b.msaSource.assign(cells, 2);
  b.msaPaired.resize(cells);
  for (size_t k = 0; k < cells; ++k) b.msaPaired[k] = static_cast<int>(k & 1u);
  return b;
}

void testVariantAccessorsAndEdgeCases() {
  lf::Entries e;
  e.m("m.num", 42.5);
  e.flag("m.flag_t", true);
  e.flag("m.flag_f", false);
  e.text("m.text", "model_ptm");
  e.empty("t.empty");

  std::vector<float> vfCopy = {1.5f, -2.25f};
  std::vector<float> vfMove = {3.5f, 4.5f, 5.5f};
  std::vector<float> vfEmpty;
  std::vector<int> viCopy = {10, -20};
  std::vector<int> viMove = {30, 40, 50};
  std::vector<int> viEmpty;
  std::vector<double> vd = {0.5, -1.25};

  lf::RawWords rf(2), ri(2), rEmpty;
  rf.asFloat()[0] = 7.25f; rf.asFloat()[1] = 8.5f;
  ri.asInt()[0] = 77; ri.asInt()[1] = -88;
  assert(rf.aligned32() && ri.aligned32() && rEmpty.empty() && rEmpty.data() == nullptr);

  e.t("t.copy", vfCopy);
  e.t("t.move", std::move(vfMove));
  e.t("t.empty_vec", std::move(vfEmpty));
  e.t("t.double", vd);
  e.tRaw("t.raw", std::move(rf));
  e.tRaw("t.raw_empty", std::move(rEmpty));
  e.i("i.copy", viCopy);
  e.i("i.move", std::move(viMove));
  e.i("i.empty_vec", std::move(viEmpty));
  e.iRaw("i.raw", std::move(ri));
  e.iRaw("i.raw_empty", lf::RawWords{});

  // Backwards-compatible public .kind/.name/.value + additive accessors on meta entries
  assert(e.list[0].kind == 'm' && e.list[0].isMeta() && !e.list[0].isFloat() && !e.list[0].isInt());
  assert(e.list[0].name == "m.num" && e.list[0].value == "42.5");
  assert(e.list[0].size() == 0 && e.list[0].bytes() == 0 && e.list[0].data() == nullptr);
  assert(e.list[0].asFloat() == nullptr && e.list[0].asInt() == nullptr);
  assert(e.list[1].value == "1" && e.list[2].value == "0" && e.list[3].value == "model_ptm");

  // Empty float tensor
  assert(e.list[4].kind == 't' && e.list[4].isFloat() && !e.list[4].isMeta() && !e.list[4].isInt());
  assert(e.list[4].size() == 0 && e.list[4].bytes() == 0 && e.list[4].data() == nullptr);
  assert(e.list[4].asFloat() == nullptr && e.list[4].asInt() == nullptr && e.list[4].value.empty());

  // Float vector & RawWords entries expose typed pointers regardless of storage alternative
  assert(e.list[5].isFloat() && e.list[5].size() == 2 && e.list[5].bytes() == 8);
  assert(e.list[5].asFloat()[0] == 1.5f && e.list[5].asFloat()[1] == -2.25f && e.list[5].asInt() == nullptr);
  assert(e.list[6].isFloat() && e.list[6].size() == 3 && e.list[6].asFloat()[2] == 5.5f && e.list[6].asInt() == nullptr);
  assert(e.list[7].isFloat() && e.list[7].size() == 0 && e.list[7].data() == nullptr && e.list[7].asFloat() == nullptr);
  assert(e.list[8].isFloat() && e.list[8].size() == 2 && e.list[8].asFloat()[0] == 0.5f && e.list[8].asFloat()[1] == -1.25f);
  assert(e.list[9].isFloat() && e.list[9].size() == 2 && e.list[9].asFloat()[0] == 7.25f && e.list[9].asInt() == nullptr);
  assert(e.list[10].isFloat() && e.list[10].size() == 0 && e.list[10].data() == nullptr);

  // Int vector & RawWords entries expose typed pointers regardless of storage alternative
  assert(e.list[11].isInt() && e.list[11].kind == 'i' && e.list[11].size() == 2);
  assert(e.list[11].asInt()[0] == 10 && e.list[11].asInt()[1] == -20 && e.list[11].asFloat() == nullptr);
  assert(e.list[12].isInt() && e.list[12].size() == 3 && e.list[12].asInt()[2] == 50 && e.list[12].asFloat() == nullptr);
  assert(e.list[13].isInt() && e.list[13].size() == 0 && e.list[13].data() == nullptr && e.list[13].asInt() == nullptr);
  assert(e.list[14].isInt() && e.list[14].size() == 2 && e.list[14].asInt()[0] == 77 && e.list[14].asInt()[1] == -88);
  assert(e.list[15].isInt() && e.list[15].size() == 0 && e.list[15].data() == nullptr);
  assert(e.list[14].value.empty());

  // Adversarial kind flip must not type-pun std::vector<float> as int* or std::vector<int> as float*
  {
    lf::Entries::E flippedF = e.list[6];
    flippedF.kind = 'i';
    assert(flippedF.asInt() == nullptr && flippedF.asFloat() == nullptr);

    lf::Entries::E flippedI = e.list[12];
    flippedI.kind = 't';
    assert(flippedI.asFloat() == nullptr && flippedI.asInt() == nullptr);
  }

  // Copy construction & copy assignment (copy-and-swap) preserve exact content
  lf::Entries copyCtor = e;
  assert(entriesByteEqual(e, copyCtor));
  lf::Entries copyAssign;
  copyAssign.m("other", 1.0);
  copyAssign = e;
  assert(entriesByteEqual(e, copyAssign));
  const lf::Entries& selfRef = copyAssign;
  copyAssign = selfRef;
  assert(entriesByteEqual(e, copyAssign));

  // RawWords overflow guards
  bool threwAlloc = false, threwZeroed = false;
  try { lf::RawWords bad(std::numeric_limits<size_t>::max() / 2); } catch (const std::bad_alloc&) { threwAlloc = true; }
  try { (void)lf::RawWords::zeroed(std::numeric_limits<size_t>::max() / 2); } catch (const std::bad_alloc&) { threwZeroed = true; }
  assert(threwAlloc && threwZeroed);
}

void testAddBatchSsotParity() {
  namespace fs = std::filesystem;
  const fs::path base = fs::temp_directory_path() / "cf_entries_variant_test";
  std::error_code ec;
  fs::remove_all(base, ec);

  for (bool pairedBits : {false, true}) {
    for (bool withBondMatrix : {true, false}) {
      for (bool keepStructural : {false, true}) {
        const lf::Batch ref = makeFullBatch(pairedBits);
        lf::Entries eCopy;
        lf::addBatch(eCopy, ref, withBondMatrix);

        lf::Batch bMove = ref;
        lf::Entries eConsume;
        lf::addBatchConsume(eConsume, bMove, withBondMatrix, keepStructural);

        assert(entriesByteEqual(eCopy, eConsume));

        // Verify post-consume retention guarantees
        assert(!bMove.aatype.empty() && !bMove.residueIndex.empty() && !bMove.asymId.empty());
        assert(!bMove.refPos.empty() && !bMove.refMask.empty() && !bMove.refElement.empty());
        assert(bMove.profile.empty() && bMove.deletionMean.empty() && bMove.tokenIndex.empty());
        if (keepStructural) {
          assert(!bMove.refCharge.empty() && !bMove.refAtomNameChars.empty() && !bMove.refSpaceUid.empty());
          assert(!bMove.entityId.empty() && !bMove.symId.empty());
          if (withBondMatrix) assert(!bMove.bondMatrix.empty());
        } else {
          assert(bMove.refCharge.empty() && bMove.refAtomNameChars.empty() && bMove.refSpaceUid.empty());
          assert(bMove.entityId.empty() && bMove.symId.empty());
          if (withBondMatrix) assert(bMove.bondMatrix.empty());
        }

        // Write model.bin & model.idx and check byte-exact parity
        const fs::path d1 = base / "copy", d2 = base / "consume";
        eCopy.write(d1.string());
        eConsume.write(d2.string());
        assert(readAll(d1 / "model.idx") == readAll(d2 / "model.idx"));
        assert(readAll(d1 / "model.bin") == readAll(d2 / "model.bin"));
        assert(!fs::exists(d1 / "model.idx.tmp") && !fs::exists(d2 / "model.idx.tmp"));
      }
    }
  }

  // Prepacked overrides (msa, source, paired) parity
  {
    const lf::Batch ref = makeFullBatch(false);
    lf::Entries eCopy;
    lf::addBatch(eCopy, ref, true);

    lf::Batch bPre = ref;
    lf::RawWords preMsa = lf::packMsaCellsRaw(ref);
    lf::RawWords preSrc(ref.msaSource.size()), prePrd(ref.msaPaired.size());
    std::memcpy(preSrc.data(), ref.msaSource.data(), ref.msaSource.size() * 4);
    std::memcpy(prePrd.data(), ref.msaPaired.data(), ref.msaPaired.size() * 4);

    lf::Entries ePre;
    lf::addBatchConsume(ePre, bPre, true, false, nullptr, &preMsa, &preSrc, &prePrd);
    assert(entriesByteEqual(eCopy, ePre));
  }

  // PreallocPacked path parity
  {
    const lf::Batch ref = makeFullBatch(false);
    lf::Entries eCopy;
    lf::addBatch(eCopy, ref, true);

    lf::Batch bPre = ref;
    std::vector<int> prealloc(ref.msa.size(), 0);
    lf::Entries ePre;
    lf::addBatchConsume(ePre, bPre, true, false, &prealloc);
    assert(entriesByteEqual(eCopy, ePre));
    assert(prealloc.empty());
  }

  // Negative & mismatched dimensions on prepacked overrides throw std::runtime_error cleanly
  {
    lf::Batch bad = makeFullBatch(false);
    bad.sequences = -1;
    lf::RawWords rw(4);
    lf::Entries e;
    bool threwNeg = false;
    try { lf::addBatchConsume(e, bad, true, false, nullptr, &rw); } catch (const std::runtime_error&) { threwNeg = true; }
    assert(threwNeg);
  }

  fs::remove_all(base, ec);
}

}  // namespace

int main() {
  testVariantAccessorsAndEdgeCases();
  testAddBatchSsotParity();
  std::printf("entries_variant_test: PASS (sizeof(Entries::E)=%zu)\n", sizeof(lf::Entries::E));
  return 0;
}
