// BioEmu2 @7846769's physicality report, matching LocalFold's
// shared/bioemu2/physicality.js. No coordinates are changed or samples removed.
#pragma once
#include <type_traits>
#include "bioemu2_steering.h"
#include "input_files.h"

namespace lf::bioemu2::physicality {
using namespace lf::input;
using Pair = std::pair<int,int>;
using Window = std::pair<double,double>;
using Point = std::array<double,3>;
inline Pair pair(int a, int b) { return std::minmax(a,b); }
inline std::pair<std::string,std::string> pair(std::string a, std::string b) { return std::minmax(a,b); }
inline const std::vector<std::string>& standards() {
  static const std::vector<std::string> names = {"ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
      "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"};
  return names;
}
inline bool standard(const std::string& name) { return std::find(standards().begin(),standards().end(),name)!=standards().end(); }
struct Reference {
  std::set<std::string> atoms;
  std::set<std::pair<std::string,std::string>> side;
};
inline const std::map<std::string,Reference>& references() {
  static const auto refs = [] {
    std::map<std::string,Reference> out;
    for (const auto& name:standards()) {
      const auto c = parseCcdComponent(standardComponentTexts().at(name));
      auto& r = out[name];
      for (const auto& a:c.atoms) if(a.element!=1 && a.name!="OXT") r.atoms.insert(a.name);
      for (const auto& b:c.bonds) {
        const auto a=c.atoms.at(b.from).name, d=c.atoms.at(b.to).name;
        const auto key=pair(a,d);
        if(r.atoms.count(a) && r.atoms.count(d) && key!=pair("N","CA") && key!=pair("CA","C") && key!=pair("C","O")) r.side.insert(key);
      }
    }
    return out;
  }();
  return refs;
}
template<class T> inline Json list(const std::vector<T>& values) {
  Json out=array(); for(const auto& v:values) {
    if constexpr(std::is_same_v<T,std::string>) out.a.push_back(value(v));
    else out.a.push_back(number(v));
  } return out;
}
inline Json pairs(const std::vector<Pair>& values) {
  Json out=array(); for(auto [a,b]:values) { Json row=array(); row.a={number(a),number(b)}; out.a.push_back(row); } return out;
}
// Save the exact consumed topology before GPU execution, including atoms a
// predictor might omit. Coordinates are joined to these identities afterward.
template<class Numbering> inline Json metadata(const Features& f,const Job& job,Numbering numbering) {
  Json out=object();
  field(out,"names")=list(f.names); field(out,"labels")=list(f.labels);
  field(out,"residueIdx")=list(f.residueIdx); field(out,"atomAsym")=list(f.atomAsym); field(out,"element")=list(f.element);
  std::vector<int> positions;
  for(size_t i=0;i<f.atomKeys.size();++i) positions.push_back(modelPosition(f,i));
  if(positions!=f.residueIdx) field(out,"modelResidueIdx")=list(positions);
  field(out,"bonds")=pairs(Graph(f).bonds);
  Json keys=array(); std::map<std::tuple<std::string,int,std::string>,int> index;
  for(size_t i=0;i<f.atomKeys.size();++i) {
    const auto& [chain,residue,atom]=f.atomKeys[i]; index[f.atomKeys[i]]=(int)i;
    Json row=array(); row.a={value(chain),number(numbering(chain,residue)),value(atom)}; keys.a.push_back(row);
  }
  field(out,"atomKeys")=keys;
  std::vector<Pair> declared;
  for(const auto* list:{&job.bonds,&job.coordination})   // (every declared bond, as colabfold-jax's bioemu2_physicality reads bonded_atom_pairs)
    for(const auto& [a,b]:*list) declared.push_back({index.at({a.chain,a.residue,a.atom}),index.at({b.chain,b.residue,b.atom})});
  field(out,"declared")=pairs(declared);
  return out;
}

struct Protein {
  std::vector<int> idx,res,chain,resOf,position;
  std::vector<std::string> names,labels,elements;
  std::vector<Pair> spans,bonds,declared;
  std::set<int> ligand,backbone;
  explicit Protein(const Json& data) {
    auto requireArray=[&](const char* key) -> const std::vector<Json>& {
      const auto* node=data.get(key);
      if(!node || !node->isArray()) throw std::runtime_error(std::string("Missing physicality ")+key);
      return node->a;
    };
    const auto& all=requireArray("names");
    auto requireSameLength=[&](const char* key) -> const std::vector<Json>& {
      const auto& arr=requireArray(key);
      if(arr.size()!=all.size()) throw std::runtime_error(std::string("Invalid physicality ")+key+" length");
      return arr;
    };
    const auto& atomAsym=requireSameLength("atomAsym");
    const auto& residueIdx=requireSameLength("residueIdx");
    const auto& labelArr=requireSameLength("labels");
    const auto& elemArr=requireSameLength("element");
    const auto* model=data.get("modelResidueIdx");
    if(model && (!model->isArray() || model->a.size()!=all.size()))
      throw std::runtime_error("Invalid physicality model residue positions");
    std::map<int,std::set<int>> chains; std::set<int> hasStandard;
    for(size_t i=0;i<all.size();++i) {
      if(!all[i].isString()) throw std::runtime_error("physicality atom name must be a string");
      int c=integer(atomAsym[i],"physicality chain");
      chains[c].insert(integer(residueIdx[i],"physicality residue",INT32_MIN));
      if(!labelArr[i].isString()) throw std::runtime_error("physicality residue label must be a string");
      if(standard(labelArr[i].s)) hasStandard.insert(c);
    }
    std::map<int,int> where;
    for(size_t i=0;i<all.size();++i) {
      int c=(int)atomAsym[i].n;
      if(chains[c].size()<2 || !hasStandard.count(c)) continue;
      where[(int)i]=(int)idx.size();idx.push_back((int)i);
      names.push_back(all[i].s);labels.push_back(labelArr[i].s);
      res.push_back((int)residueIdx[i].n);chain.push_back(c);
      position.push_back(model ? integer(model->a[i],"physicality model residue",INT32_MIN) : res.back());
      int z=integer(elemArr[i],"physicality element");
      if(z>(int)elementSymbols().size()) throw std::runtime_error("Invalid physicality element");
      elements.push_back(z ? elementSymbols()[z-1] : "X");
    }
    auto edges=[&](const char* key) {
      std::set<Pair> unique;
      const auto& rows=requireArray(key);
      for(const auto& row:rows) {
        if(!row.isArray() || row.a.size()!=2) throw std::runtime_error("Invalid physicality edge");
        int a=integer(row.a[0],"physicality atom"),b=integer(row.a[1],"physicality atom");
        if((size_t)a>=all.size() || (size_t)b>=all.size()) throw std::runtime_error("Physicality edge outside topology");
        if(where.count(a) && where.count(b)) unique.insert(pair(where.at(a),where.at(b)));
      }
      return std::vector<Pair>(unique.begin(),unique.end());
    };
    bonds=edges("bonds");declared=edges("declared");
    for(int lo=0,k=1;k<=(int)idx.size();++k) if(k==(int)idx.size() || res[k]!=res[lo] || chain[k]!=chain[lo]) { spans.push_back({lo,k});lo=k; }
    resOf.resize(idx.size());
    for(size_t k=0;k<spans.size();++k) for(int a=spans[k].first;a<spans[k].second;++a) resOf[a]=(int)k;
    std::map<int,std::set<std::pair<std::string,std::string>>> internal;
    for(auto [a,b]:bonds) if(resOf[a]==resOf[b]) internal[resOf[a]].insert(pair(names[a],names[b]));
    const std::set<std::string> ligandNames={"LIG","L01","L02","L03","L04","L05","L06","L07","L08","L09"};
    for(size_t k=0;k<spans.size();++k) {
      const int lo=spans[k].first;
      if(ligandNames.count(labels[lo])) ligand.insert((int)k);
      const auto& b=internal[(int)k];
      if(standard(labels[lo]) || (b.count(pair("N","CA")) && b.count(pair("CA","C")) && b.count(pair("C","O")))) backbone.insert((int)k);
    }
  }
};
inline Window window(const Protein& p,int a,int b) {
  const auto e=pair(p.elements[a],p.elements[b]);
  if(e==pair("S","S")) return {1.8,2.25};
  static const std::map<std::pair<std::string,std::string>,Window> windows={
    {pair("C","C"),{1.1,1.8}},{pair("C","N"),{1.1,1.7}},{pair("C","O"),{1,1.6}},
    {pair("C","S"),{1.55,2.1}},{pair("C","SE"),{1.7,2.25}}};
  auto it=windows.find(e);return it==windows.end()?Window{1,1.9}:it->second;
}
using Stats=std::map<std::string,int>;
inline Stats topology(const Protein& p) {
  int duplicates=0,mismatch=0;
  std::set<std::pair<std::string,std::string>> expected,current;
  auto tag=[&](int r,const std::string& atom){return p.labels[p.spans[r].first]+std::to_string(r)+"-"+atom;};
  std::map<int,int> previous;
  for(size_t k=0;k<p.spans.size();++k) {
    auto [lo,hi]=p.spans[k];int c=p.chain[lo];
    if(p.ligand.count((int)k)) {previous.erase(c);continue;}
    std::set<std::string> have(p.names.begin()+lo,p.names.begin()+hi);
    duplicates+=(int)have.size()!=hi-lo;
    bool standardResidue=standard(p.labels[lo]);
    if(standardResidue) mismatch+=have!=references().at(p.labels[lo]).atoms;
    if(p.backbone.count((int)k)) {
      auto add=[&](const std::string& a,const std::string& b){expected.insert(pair(tag((int)k,a),tag((int)k,b)));};
      add("N","CA");add("CA","C");add("C","O");
      if(standardResidue) for(const auto& [a,b]:references().at(p.labels[lo]).side) add(a,b);
      if(previous.count(c) && p.position[lo]==p.position[p.spans[previous[c]].first]+1LL)
        expected.insert(pair(tag(previous[c],"C"),tag((int)k,"N")));
      previous[c]=(int)k;
    } else previous.erase(c);
  }
  auto label=[&](int a){return tag(p.resOf[a],p.names[a]);};
  for(auto [a,b]:p.declared) if(standard(p.labels[a]) && standard(p.labels[b])) expected.insert(pair(label(a),label(b)));
  for(auto [a,b]:p.bonds) {
    auto edge=pair(label(a),label(b));
    if((standard(p.labels[a]) && standard(p.labels[b]) && !p.ligand.count(p.resOf[a]) && !p.ligand.count(p.resOf[b])) || expected.count(edge)) current.insert(edge);
  }
  int different=0;for(const auto& e:expected) different+=!current.count(e);for(const auto& e:current) different+=!expected.count(e);
  return {{"duplicate_atoms",duplicates},{"atoms_mismatch",mismatch},{"bonds_mismatch",different}};
}
inline double distance2(const std::vector<Point>& c,int a,int b) {
  double total=0;for(int k=0;k<3;++k){double v=c[a][k]-c[b][k];total+=v*v;}return total;
}
inline Stats geometry(const Protein& p,const std::vector<Point>& c) {
  Stats stats;for(const char* k:{"bad_bonds_backbone","bad_bonds_sidechain","bad_bonds_sulfur","within_residue_clashes",
      "valence_exceeded","isolated_atoms","same_chain_residue_clashes","cross_chain_residue_clashes","non_finite_atoms"}) stats[k]=0;
  for(const auto& xyz:c) if(!std::all_of(xyz.begin(),xyz.end(),[](double v){return std::isfinite(v);})) ++stats["non_finite_atoms"];
  if(stats["non_finite_atoms"]) return stats;
  auto outside=[&](int a,int b,Window w){double d=std::sqrt(distance2(c,a,b));return d<w.first || d>w.second;};
  std::vector<bool> bad(p.spans.size(),false);std::set<int> checked;std::set<Pair> covered;
  std::map<int,int> previous;
  const std::set<std::string> backbone={"N","CA","C","O"};
  for(size_t k=0;k<p.spans.size();++k) {
    auto [lo,hi]=p.spans[k];int chain=p.chain[lo];
    if(p.ligand.count((int)k)) {previous.erase(chain);continue;}
    checked.insert((int)k);std::map<std::string,int> by;
    for(int a=lo;a<hi;++a) by[p.names[a]]=a;
    const bool standardResidue=standard(p.labels[lo]);
    if(standardResidue) {
      bad[k]=(int)by.size()!=hi-lo;
      for(const auto& name:references().at(p.labels[lo]).atoms) if(!backbone.count(name) && !by.count(name)) bad[k]=true;
    }
    if(p.backbone.count((int)k)) {
      const std::vector<std::tuple<std::string,std::string,Window>> main={
        {"N","CA",{1.25,1.70}},{"CA","C",{1.35,1.70}},{"C","O",{.95,1.5}},{"C","OXT",{.95,1.5}}};
      auto add=[&](int a,int b,Window w){stats["bad_bonds_backbone"]+=outside(a,b,w);covered.insert(pair(a,b));};
      for(const auto& [a,b,w]:main) if(by.count(a) && by.count(b)) add(by[a],by[b],w);
      if(previous.count(chain) && by.count("N") && p.position[lo]==p.position[previous[chain]]+1LL)
        add(previous[chain],by["N"],{1.05,1.65});
      if(by.count("C")) previous[chain]=by["C"];else previous.erase(chain);
    } else previous.erase(chain);
    if(!standardResidue) continue;
    for(const auto& [a,b]:references().at(p.labels[lo]).side) if(by.count(a) && by.count(b)) {
      bad[k]=bad[k] || outside(by[a],by[b],window(p,by[a],by[b]));covered.insert(pair(by[a],by[b]));
    }
    for(auto a=by.begin();a!=by.end();++a) for(auto b=std::next(a);b!=by.end();++b) if(distance2(c,a->second,b->second)<.25) bad[k]=true;
  }
  for(auto [a,b]:p.bonds) {
    if(p.elements[a]=="S" && p.elements[b]=="S") stats["bad_bonds_sulfur"]+=outside(a,b,{1.8,2.25});
    if(covered.count({a,b}) || !checked.count(p.resOf[a]) || !checked.count(p.resOf[b])) continue;
    if(outside(a,b,window(p,a,b))) bad[p.resOf[a]]=bad[p.resOf[b]]=true;
  }
  for(int r:checked) stats["bad_bonds_sidechain"]+=bad[r];
  const int n=(int)c.size();std::set<Pair> bonded(p.bonds.begin(),p.bonds.end());
  std::vector<bool> protein(n),eligible(n),cys(n);std::vector<int> inferred(n),neighbors(n),partners(n);
  for(int a=0;a<n;++a) {
    protein[a]=!p.ligand.count(p.resOf[a]);
    eligible[a]=protein[a] && !backbone.count(p.names[a]) && p.names[a]!="OXT" &&
      (!standard(p.labels[a]) || references().at(p.labels[a]).atoms.count(p.names[a]));
    cys[a]=p.labels[a]=="CYS" && p.names[a]=="SG" && p.elements[a]=="S";
  }
  // The JS oracle uses a cell list. Keep storage linear in the input size;
  // only neighboring cells are visited, never an N-by-N distance matrix.
  using Cell=std::array<double,3>;
  std::map<Cell,std::vector<int>> cells;
  auto cell=[&](int a){return Cell{std::floor(c[a][0]/2.25),std::floor(c[a][1]/2.25),std::floor(c[a][2]/2.25)};};
  for(int a=0;a<n;++a) cells[cell(a)].push_back(a);
  auto visit=[&](bool sulfurOnly,auto f){
    for(int a=0;a<n;++a) {
      if(sulfurOnly && !cys[a]) continue;
      const auto at=cell(a);
      for(int x=-1;x<=1;++x) for(int y=-1;y<=1;++y) for(int z=-1;z<=1;++z) {
        const Cell near={at[0]+x,at[1]+y,at[2]+z};
        // At large finite coordinates a unit offset can round back to the centre.
        if((x && near[0]==at[0]) || (y && near[1]==at[1]) || (z && near[2]==at[2])) continue;
        auto found=cells.find(near);if(found==cells.end()) continue;
        for(int b:found->second) if(b>a && (!sulfurOnly || cys[b])) {
          double d=distance2(c,a,b);if(d<=2.25*2.25) f(a,b,d);
        }
      }
    }
  };
  visit(true,[&](int a,int b,double d){if(p.resOf[a]!=p.resOf[b] && d>=1.8*1.8){++partners[a];++partners[b];}});
  visit(false,[&](int a,int b,double d){
    bool bond=bonded.count({a,b}),pp=protein[a] && protein[b];
    if(pp && d<1) ++stats["within_residue_clashes"];
    if(pp && d<=1.9*1.9){++inferred[a];++inferred[b];}
    double maxNeighbor=bond?std::max(2.,window(p,a,b).second):2.;
    if(pp && d<=maxNeighbor*maxNeighbor){++neighbors[a];++neighbors[b];}
    bool clash=d<4;
    if(cys[a] && cys[b] && p.resOf[a]!=p.resOf[b] && d>=1.8*1.8 && d<=2.25*2.25 && partners[a]==1 && partners[b]==1) clash=false;
    if(p.resOf[a]!=p.resOf[b] && !bond && clash) {
      if(p.chain[a]==p.chain[b]) {if(eligible[a] && eligible[b]) ++stats["same_chain_residue_clashes"];}
      else ++stats["cross_chain_residue_clashes"];
    }
  });
  const std::map<std::string,int> maxNeighbors={{"C",4},{"N",4},{"O",2},{"S",6},{"P",5}};
  for(int a=0;a<n;++a) {
    auto it=maxNeighbors.find(p.elements[a]);stats["valence_exceeded"]+=inferred[a]>(it==maxNeighbors.end()?4:it->second);
    stats["isolated_atoms"]+=protein[a] && neighbors[a]==0;
  }
  return stats;
}
inline Json check(const Json& data,const std::vector<Point>& coordinates,const std::string& mode) {
  const std::vector<std::string> checks={"bad_bonds_backbone","bad_bonds_sidechain","bad_bonds_sulfur","within_residue_clashes",
    "valence_exceeded","isolated_atoms","same_chain_residue_clashes","cross_chain_residue_clashes","duplicate_atoms","atoms_mismatch","bonds_mismatch"};
  const std::map<std::string,std::vector<double>> presets={
    {"no_violations",{0,0,0,0,0,0,0,0,0,0,0}},{"high_quality",{5,10,0,5,10,1,10,5,0,0,0}},
    {"high_quality_per_residue",{.05,.1,0,.05,.1,.01,.1,.05,0,0,0}}};
  if(mode!="no_filter" && !presets.count(mode)) throw std::runtime_error("Invalid --physicality preset: "+mode);
  Json result=object();field(result,"status")=value("not_checked");field(result,"reason")={};field(result,"mode")=value(mode);field(result,"stats")=object();
  if(mode=="no_filter") return result;
  Protein p(data);if(p.idx.empty()) return result;
  const auto* namesNode=data.get("names");
  if(!namesNode || !namesNode->isArray() || coordinates.size()!=namesNode->a.size())
    throw std::runtime_error("Physicality coordinates do not match the expected topology");
  std::vector<Point> selected;for(int i:p.idx) selected.push_back(coordinates.at(i));
  auto stats=geometry(p,selected);const auto graph=topology(p);stats.insert(graph.begin(),graph.end());
  std::string reason=stats["non_finite_atoms"]?"non_finite_atoms":"";
  if(reason.empty()) for(size_t i=0;i<checks.size();++i) {
    double v=stats.at(checks[i]);if(mode=="high_quality_per_residue") v/=p.spans.size();
    if(v>presets.at(mode)[i]) {reason=checks[i];break;}
  }
  field(result,"status")=value(reason.empty()?"passed":"rejected");if(!reason.empty()) field(result,"reason")=value(reason);
  for(const auto& [k,v]:stats) field(field(result,"stats"),k)=number(v);
  return result;
}
} // namespace lf::bioemu2::physicality
