// Verify authored CCD stereo against its reference geometry before any model
// sees it. Uses the existing native CIP ranking implementation (canon_rank.h).
#pragma once
#include "input_files.h"
#include "canon_rank.h"
#include "ccd_metal.h"

namespace lf::input {
using Vec3 = std::array<double,3>;
inline Vec3 minus(const Vec3& a, const Vec3& b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
inline double dot(const Vec3& a, const Vec3& b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
inline double determinant(const Vec3& a, const Vec3& b, const Vec3& c) {
  return a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0]);
}
inline void validateStereo(const Block& block, bool annotated = true) {
  if (const auto found = block.find("chem_comp_bond"); found != block.end()) {
    const auto& bonds = found->second;
    if (annotated) for (size_t i = 0; i < bonds.at("atom_id_1").size(); ++i)
      rejectDeclaredCcdMetalBond(upper(at(bonds, "pdbx_metal_coordination_flag", i)),
                                upper(at(bonds, "pdbx_metal_pi_flag", i)),
                                bonds.count("comp_id") ? at(bonds, "comp_id", i) :
                                block.count("chem_comp") ? at(block.at("chem_comp"), "id", 0) : "");
  }
  if (!block.count("chem_comp_atom")) return;
  const auto& atoms = block.at("chem_comp_atom");
  const auto n = atoms.at("atom_id").size();
  std::map<std::string,int> indices;
  std::vector<Vec3> xyz;
  std::vector<std::string> stereo;
  chem::Graph g;
  bool ideal = true;
  for (size_t i = 0; i < n; ++i) for (const auto* axis : {"x", "y", "z"})
    ideal &= std::isfinite(rfd4p::cif::safeFloat(at(atoms, std::string("pdbx_model_Cartn_")+axis+"_ideal", i)));
  for (size_t i = 0; i < n; ++i) {
    const auto name = at(atoms,"atom_id",i);
    if (!indices.emplace(name,(int)i).second) throw std::runtime_error("Duplicate CCD atom name " + name);
    chem::Atom a;
    a.symbol=at(atoms,"type_symbol",i); a.element=elementNumber(upper(a.symbol));
    a.charge=integer(number(rfd4p::cif::safeFloat(at(atoms,"charge",i),0)),"CCD charge",INT32_MIN);
    a.hasHydrogens=true; // The authored graph, with no inferred atoms.
    g.atoms.push_back(a);
    Vec3 point;
    for (int k=0;k<3;++k) point[k]=rfd4p::cif::safeFloat(at(atoms,
        (ideal ? "pdbx_model_Cartn_" : "model_Cartn_")+std::string(1,"xyz"[k])+(ideal ? "_ideal" : ""),i));
    xyz.push_back(point); stereo.push_back(at(atoms,"pdbx_stereo_config",i));
  }
  g.writtenNeighbours.resize(n);
  const auto bondsIt=block.find("chem_comp_bond");
  if (bondsIt!=block.end()) {
    const auto& bonds=bondsIt->second;
    for (size_t i=0;i<bonds.at("atom_id_1").size();++i) {
      const auto left=indices.find(at(bonds,"atom_id_1",i)),right=indices.find(at(bonds,"atom_id_2",i));
      if (left==indices.end() || right==indices.end()) throw std::runtime_error("CCD bond names an absent atom");
      const auto order=upper(at(bonds,"value_order",i));
      double numeric=order=="SING"?1:order=="DOUB"?2:order=="TRIP"?3:order=="AROM"?1.5:0;
      if (!numeric) throw std::runtime_error("Cannot validate CCD bond order " + order);
      const int index=(int)g.bonds.size();
      g.bonds.push_back({left->second,right->second,numeric});
      g.writtenNeighbours[left->second].push_back(index); g.writtenNeighbours[right->second].push_back(index);
    }
  }
  bool asked=false;
  for (const auto& s:stereo) asked|=s=="R" || s=="S";
  if (bondsIt!=block.end()) for (const auto& [k,values]:bondsIt->second)
    if(k=="pdbx_stereo_config") for(const auto& s:values) asked|=s=="E" || s=="Z";
  if (!asked) return;
  if (!n) throw std::runtime_error("Empty stereochemical CCD");
  const auto molecule=chem::canon::rdkitMolecule(g);
  const auto ranks=chem::canon::assignAtomCIPRanks(molecule);
  const auto adjacency=chem::adjacency(g);
  auto finite=[&](int i) {
    for(double v:xyz[i]) if(!std::isfinite(v)) throw std::runtime_error("Unresolved local CCD stereochemistry; provide complete reference coordinates");
  };
  auto priority=[&](std::vector<int> neighbors) {
    std::sort(neighbors.begin(),neighbors.end(),[&](int a,int b){return ranks[a]>ranks[b];});
    for(size_t i=1;i<neighbors.size();++i) if(ranks[neighbors[i]]==ranks[neighbors[i-1]])
      throw std::runtime_error("Native CIP ranks cannot distinguish this authored CCD stereocentre");
    return neighbors;
  };
  for(size_t i=0;i<n;++i) {
    if(stereo[i]!="R" && stereo[i]!="S") continue;
    std::vector<int> neighbors;
    for(const auto& b:adjacency[i]) neighbors.push_back(b.atom);
    // (three neighbours and a lone pair - SAM's sulfonium SD, a sulfoxide, a phosphine: the lone pair ranks lowest, as
    // RDKit's CIP has it, and points away from the other three, so the centre itself stands in for it in the volume)
    if(neighbors.size()!=4 && neighbors.size()!=3)
      throw std::runtime_error("Authored tetrahedral CCD stereo requires three or four explicit reference neighbors");
    neighbors=priority(neighbors);
    for(int j:neighbors) finite(j);
    finite((int)i);
    const Vec3& last=neighbors.size()==4 ? xyz[neighbors[3]] : xyz[i];
    const double volume=determinant(minus(xyz[neighbors[0]],last),minus(xyz[neighbors[1]],last),minus(xyz[neighbors[2]],last));
    if(std::abs(volume)<1e-8) throw std::runtime_error("Degenerate tetrahedral CCD reference geometry");
    if(stereo[i]!=(volume<0?"R":"S")) throw std::runtime_error("Declared CCD stereochemistry conflicts with its reference geometry");
  }
  if(bondsIt==block.end()) return;
  const auto& bonds=bondsIt->second;
  for(size_t i=0;i<g.bonds.size();++i) {
    const auto expected=at(bonds,"pdbx_stereo_config",i);
    if(expected!="E" && expected!="Z") continue;
    const auto& bond=g.bonds[i];
    if(bond.order!=2) throw std::runtime_error("E/Z stereo requires a double bond");
    auto first=[&](int atom,int other) {
      std::vector<int> neighbors;
      for(const auto& b:adjacency[atom]) if(b.atom!=other) neighbors.push_back(b.atom);
      // (one substituent and a lone pair - benzamidine's imine N1: the lone pair ranks lowest, so the substituent decides)
      if(neighbors.size()!=1 && neighbors.size()!=2)
        throw std::runtime_error("E/Z stereo requires one or two explicit reference substituents at each endpoint");
      return priority(neighbors)[0];
    };
    int a=first(bond.from,bond.to),b=first(bond.to,bond.from);
    for(int j:{a,b,bond.from,bond.to}) finite(j);
    const auto axis=minus(xyz[bond.to],xyz[bond.from]);
    auto left=minus(xyz[a],xyz[bond.from]),right=minus(xyz[b],xyz[bond.to]);
    const double length=dot(axis,axis);
    if(length<1e-8) throw std::runtime_error("Degenerate double-bond CCD reference geometry");
    const double l=dot(left,axis)/length,r=dot(right,axis)/length;
    for(int k=0;k<3;++k){left[k]-=l*axis[k];right[k]-=r*axis[k];}
    const double sign=dot(left,right);
    if(std::abs(sign)<1e-8) throw std::runtime_error("Degenerate E/Z CCD reference geometry");
    if(expected!=(sign>0?"Z":"E")) throw std::runtime_error("Declared CCD E/Z stereochemistry conflicts with its reference geometry");
  }
}
inline void validateCcdReferences(const std::string& text, bool annotated = true) {
  std::string part;
  for (const auto& token : rfd4p::cif::tokenize(text, true)) {
    if (!token.quoted && token.value.rfind("data_", 0) == 0 && !part.empty()) {
      validateStereo(cif(part), annotated); part.clear();
    }
    part += (token.quoted ? quote(token.value) : token.value) + "\n";
  }
  if (!part.empty()) validateStereo(cif(part), annotated);
}
} // namespace lf::input
