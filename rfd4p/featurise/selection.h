// Upstream's selection language, natively: `atomworks.io.utils.query.QueryExpression` and its
// `sel('...')` path DSL, as RFD4-Proteina's `resolve_mask` evaluates a condition's `select:`.
//
// 🔴 A PORT OF shared/rfd4p/pipeline/query.js, NOT A SECOND READING OF THE LANGUAGE. The query
// is a PYTHON expression evaluated with numpy's semantics, and every way that differs from what
// it reads like - `&` binding tighter than a comparison, chained comparisons, `np.isin` typing a
// mixed list as strings, a NameError for a bare chain id - is decided by atomworks, not here.
// This took a union of `sel(...)` terms and refused everything else; tools/check-rfd4p-query.py
// holds it, the page and atomworks to the same mask on every atom of every shipped structure.
//
// 🔴 AND A FIELD IS SPLIT AT THE TOP LEVEL ONLY. `[54,56]` contains a comma and `A/*/[1-3,7]/*`
// contains both separators, so splitting on `,` or `/` naively tears a list in half.
#pragma once
#include "atoms.h"
#include <charconv>
#include <cstring>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace rfd4p {
namespace selection {

using std::string;
using std::vector;

/** `splitTopLevel`: split on `sep`, ignoring one inside `[...]` or quotes. */
inline vector<string> splitTopLevel(const string& s, char sep) {
  vector<string> parts;
  string buf;
  int depth = 0;
  bool inSingle = false, inDouble = false;
  for (size_t i = 0; i < s.size(); ++i) {
    const char ch = s[i];
    if (ch == '\'' && !inDouble) {
      if (inSingle && i + 1 < s.size() && s[i + 1] == '\'') { buf += "''"; ++i; continue; }
      inSingle = !inSingle;
      buf += ch;
      continue;
    }
    if (ch == '"' && !inSingle) {
      size_t bs = 0;
      for (size_t j = i; j > 0 && s[j - 1] == '\\'; --j) ++bs;
      if ((bs & 1u) == 0u) inDouble = !inDouble;
      buf += ch;
      continue;
    }
    if (!inSingle && !inDouble) {
      if (ch == '[' || ch == '(') ++depth;
      else if (ch == ']' || ch == ')') --depth;
      else if (ch == sep && depth == 0) { parts.push_back(buf); buf.clear(); continue; }
    }
    buf += ch;
  }
  parts.push_back(buf);
  return parts;
}

inline string trim(string v) {
  while (!v.empty() && isspace((unsigned char)v.front())) v.erase(v.begin());
  while (!v.empty() && isspace((unsigned char)v.back())) v.pop_back();
  return v;
}

namespace query {

struct SyntaxError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// ---------------------------------------------------------------- the tokenizer

struct Tok {
  enum T { STR, NUM, NAME, KW, OP, END } t;
  string v;
  double d = 0;
};

inline bool isKeyword(std::string_view w) {
  switch (w.size()) {
    case 2: return w == "if" || w == "in" || w == "is" || w == "or";
    case 3: return w == "and" || w == "for" || w == "not";
    case 4: return w == "else" || w == "None" || w == "True";
    case 5: return w == "await" || w == "False" || w == "yield";
    case 6: return w == "lambda";
    default: return false;
  }
}

inline string decodeEscapes(const string& body) {
  string out;
  out.reserve(body.size());
  for (size_t i = 0; i < body.size(); ++i) {
    const char c = body[i];
    if (c != '\\' || i + 1 >= body.size()) { out += c; continue; }
    const char n = body[++i];
    switch (n) {
      case 'n': out += '\n'; break;
      case 't': out += '\t'; break;
      case 'r': out += '\r'; break;
      case '\\': out += '\\'; break;
      case '\'': out += '\''; break;
      case '"': out += '"'; break;
      case 'a': out += '\x07'; break;
      case 'b': out += '\b'; break;
      case 'f': out += '\f'; break;
      case 'v': out += '\v'; break;
      case '0': out += '\0'; break;
      case '\n': break;
      default: out += '\\'; out += n;
    }
  }
  return out;
}

/** A Python number literal at `i` (query.js's one regex, by hand): its length, or 0. */
inline size_t numberLength(const string& s, size_t i, bool* complex) {
  auto in = [&](size_t k, const char* set) { return k < s.size() && strchr(set, s[k]) && s[k]; };
  auto dig = [&](size_t k) { return k < s.size() && isdigit((unsigned char)s[k]); };
  *complex = false;
  size_t j = i;
  const char* radix[3][2] = {{"xX", "0123456789abcdefABCDEF_"}, {"oO", "01234567_"}, {"bB", "01_"}};
  bool matched = false;
  if (i < s.size() && s[i] == '0') {
    for (auto& r : radix) {
      if (in(i + 1, r[0]) && in(i + 2, r[1])) {
        j = i + 2;
        while (in(j, r[1])) ++j;
        matched = true;
        break;
      }
    }
  }
  if (!matched) {
    if (dig(i)) {
      j = i;
      while (in(j, "0123456789_")) ++j;
      if (j < s.size() && s[j] == '.') ++j;
      while (in(j, "0123456789_")) ++j;
    } else if (i < s.size() && s[i] == '.' && dig(i + 1)) {
      j = i + 1;
      while (in(j, "0123456789_")) ++j;
    } else {
      return 0;
    }
    if (in(j, "eE")) {
      size_t e = j + 1;
      if (in(e, "+-")) ++e;
      if (dig(e)) {
        ++e;
        while (in(e, "0123456789_")) ++e;
        j = e;
      }
    }
  }
  if (in(j, "jJ")) { *complex = true; ++j; }
  return j - i;
}

inline vector<Tok> tokenize(const string& src) {
  vector<Tok> toks;
  static const char* OPS[] = {"**", "//", "<<", ">>", "<=", ">=", "==", "!=", "(", ")", "[", "]",
                              ",", "<", ">", "&", "|", "^", "~", "+", "-", "*", "/", "%", "@",
                              ".", ":"};
  size_t i = 0;
  while (i < src.size()) {
    const char c = src[i];
    if (isspace((unsigned char)c)) { ++i; continue; }
    // A string, with an optional prefix of one or two of r/u/b/f.
    size_t pl = 0;
    while (pl < 2 && i + pl < src.size() && strchr("rRuUbBfF", src[i + pl]) && src[i + pl]) ++pl;
    if (i + pl < src.size() && (src[i + pl] == '\'' || src[i + pl] == '"')) {
      string prefix = src.substr(i, pl);
      for (char& ch : prefix) ch = (char)tolower((unsigned char)ch);
      const char quote = src[i + pl];
      size_t j = i + pl + 1;
      const string q3(3, quote);
      const bool triple = src.compare(j - 1, 3, q3) == 0;
      if (triple) j += 2;
      string body;
      bool closed = false;
      while (j < src.size()) {
        if (src[j] == '\\' && j + 1 < src.size()) { body += src[j]; body += src[j + 1]; j += 2; continue; }
        if (triple ? src.compare(j, 3, q3) == 0 : src[j] == quote) { closed = true; j += triple ? 3 : 1; break; }
        if (!triple && src[j] == '\n') break;
        body += src[j];
        ++j;
      }
      if (!closed) throw SyntaxError("unterminated string literal");
      if (prefix.find('b') != string::npos || prefix.find('f') != string::npos) {
        throw Error(string("Unsupported node type: ") +
                    (prefix.find('b') != string::npos ? "bytes" : "JoinedStr"));
      }
      toks.push_back({Tok::STR, prefix.find('r') != string::npos ? body : decodeEscapes(body)});
      i = j;
      continue;
    }
    bool complex = false;
    if (const size_t len = numberLength(src, i, &complex)) {
      if (complex) throw Error("Unsupported node type: complex");
      string text;
      for (size_t k = i; k < i + len; ++k) if (src[k] != '_') text += src[k];
      double v = 0;
      if (text.size() > 1 && text[0] == '0' && strchr("xXoObB", text[1])) {
        const int base = strchr("xX", text[1]) ? 16 : strchr("oO", text[1]) ? 8 : 2;
        for (size_t k = 2; k < text.size(); ++k) {
          const char ch = (char)tolower((unsigned char)text[k]);
          v = v * base + (isdigit((unsigned char)ch) ? ch - '0' : ch - 'a' + 10);
        }
      } else {
        v = strtod(text.c_str(), nullptr);
      }
      Tok t{Tok::NUM, text};
      t.d = v;
      toks.push_back(t);
      i += len;
      continue;
    }
    if (isalpha((unsigned char)c) || c == '_') {
      size_t j = i;
      while (j < src.size() && (isalnum((unsigned char)src[j]) || src[j] == '_')) ++j;
      const std::string_view w(src.data() + i, j - i);
      toks.push_back({isKeyword(w) ? Tok::KW : Tok::NAME, string(w)});
      i = j;
      continue;
    }
    const char* op = nullptr;
    for (const char* o : OPS) {
      if (src.compare(i, strlen(o), o) == 0) { op = o; break; }
    }
    if (!op) throw SyntaxError(string("invalid character '") + c + "'");
    toks.push_back({Tok::OP, op});
    i += strlen(op);
  }
  toks.push_back({Tok::END, ""});
  return toks;
}

// ---------------------------------------------------------------- the parser (Python's grammar)

/** One scalar: a number (a boolean is 0/1, as numpy compares it), a string, None, or an object. */
struct Q {
  enum T { NUL, NUM, STR, OBJ } t = NUL;
  double d = 0;
  string s;
  static Q num(double v) { Q q; q.t = NUM; q.d = v; return q; }
  static Q str(string v) { Q q; q.t = STR; q.s = std::move(v); return q; }
  static Q obj() { Q q; q.t = OBJ; return q; }
};

struct Node {
  enum K { CONST, LIST, TUPLE, NAME, COMPARE, BOOL, BINOP, UNARY, CALL } k;
  Q v;
  string id, op;
  vector<string> ops;
  vector<Node> kids;   // elts / values / comparators (after `left`) / args
  bool keywords = false;
  int height = 1;
};

inline constexpr int MAX_QUERY_DEPTH = 128;

class Parser {
 public:
  explicit Parser(const string& src) : toks_(tokenize(src)) {}
  Node parse() {
    Node tree = expression();
    // 🔴 THE WHOLE STRING IS ONE EXPRESSION: `ast.parse(..., mode="eval")` refuses anything left.
    if (peek().t != Tok::END) throw SyntaxError("invalid syntax at '" + peek().v + "'");
    return tree;
  }

 private:
  vector<Tok> toks_;
  size_t p_ = 0;
  int depth_ = 0;
  struct DepthGuard {
    int& d;
    explicit DepthGuard(int& depth) : d(depth) {
      if (++d > MAX_QUERY_DEPTH) throw SyntaxError("selection query exceeds maximum nesting depth");
    }
    ~DepthGuard() { --d; }
  };
  int checkHeight(int h) const {
    if (h > MAX_QUERY_DEPTH || h + depth_ - 1 > MAX_QUERY_DEPTH)
      throw SyntaxError("selection query exceeds maximum nesting depth");
    return h;
  }
  const Tok& peek(size_t k = 0) const { return toks_[std::min(p_ + k, toks_.size() - 1)]; }
  bool isOp(const char* v, size_t k = 0) const { return peek(k).t == Tok::OP && peek(k).v == v; }
  bool isKw(const char* v, size_t k = 0) const { return peek(k).t == Tok::KW && peek(k).v == v; }
  void expectOp(const char* v) {
    if (!isOp(v)) throw SyntaxError(string("expected '") + v + "'");
    ++p_;
  }

  Node expression() {
    DepthGuard guard(depth_);
    Node e = orTest();
    if (isKw("if")) throw Error("Unsupported node type: IfExp");
    return e;
  }
  Node boolOf(const char* kw, Node (Parser::*next)()) {
    Node first = (this->*next)();
    if (!isKw(kw)) return first;
    Node n{Node::BOOL};
    n.op = kw;
    int maxH = first.height;
    n.kids.push_back(std::move(first));
    while (isKw(kw)) {
      ++p_;
      Node rhs = (this->*next)();
      maxH = std::max(maxH, rhs.height);
      n.kids.push_back(std::move(rhs));
    }
    n.height = checkHeight(maxH + 1);
    return n;
  }
  Node orTest() { return boolOf("or", &Parser::andTest); }
  Node andTest() { return boolOf("and", &Parser::notTest); }
  Node notTest() {
    if (isKw("not")) {
      DepthGuard guard(depth_);
      ++p_;
      Node child = notTest();
      Node n{Node::UNARY};
      n.op = "not";
      n.height = checkHeight(child.height + 1);
      n.kids.push_back(std::move(child));
      return n;
    }
    return comparison();
  }
  bool compOp(string* op) {
    const Tok& t = peek();
    if (t.t == Tok::OP && (t.v == "<" || t.v == ">" || t.v == "==" || t.v == ">=" || t.v == "<=" ||
                           t.v == "!=")) {
      *op = t.v;
      ++p_;
      return true;
    }
    if (isKw("in")) { ++p_; *op = "in"; return true; }
    if (isKw("not") && isKw("in", 1)) { p_ += 2; *op = "not in"; return true; }
    if (isKw("is")) {
      ++p_;
      if (isKw("not")) { ++p_; *op = "is not"; return true; }
      *op = "is";
      return true;
    }
    return false;
  }
  Node comparison() {
    Node left = bitOr();
    Node n{Node::COMPARE};
    string op;
    int maxH = left.height;
    while (compOp(&op)) {
      n.ops.push_back(std::move(op));
      Node rhs = bitOr();
      maxH = std::max(maxH, rhs.height);
      n.kids.push_back(std::move(rhs));
    }
    if (n.ops.empty()) return left;
    n.kids.insert(n.kids.begin(), std::move(left));
    n.height = checkHeight(maxH + 1);
    return n;
  }
  Node binary(Node (Parser::*next)(), std::initializer_list<const char*> ops) {
    Node left = (this->*next)();
    for (;;) {
      const char* hit = nullptr;
      for (const char* o : ops) if (isOp(o)) hit = o;
      if (!hit) return left;
      ++p_;
      Node right = (this->*next)();
      if ((std::strcmp(hit, "&") == 0 || std::strcmp(hit, "|") == 0) &&
          left.k == Node::BINOP && left.op == hit) {
        left.height = checkHeight(std::max(left.height, right.height + 1));
        left.kids.push_back(std::move(right));
        continue;
      }
      Node n{Node::BINOP};
      n.op = hit;
      n.height = checkHeight(std::max(left.height, right.height) + 1);
      n.kids.push_back(std::move(left));
      n.kids.push_back(std::move(right));
      left = std::move(n);
    }
  }
  Node factor() {
    if (isOp("+") || isOp("-") || isOp("~")) {
      DepthGuard guard(depth_);
      Node n{Node::UNARY};
      n.op = peek().v;
      ++p_;
      Node child = factor();
      n.height = checkHeight(child.height + 1);
      n.kids.push_back(std::move(child));
      return n;
    }
    return power();
  }
  Node power() {
    Node base = primary();
    if (isOp("**")) {
      DepthGuard guard(depth_);
      ++p_;
      Node exp = factor();
      Node n{Node::BINOP};
      n.op = "**";
      n.height = checkHeight(std::max(base.height, exp.height) + 1);
      n.kids.push_back(std::move(base));
      n.kids.push_back(std::move(exp));
      return n;
    }
    return base;
  }
  Node term() { return binary(&Parser::factor, {"*", "/", "//", "%", "@"}); }
  Node arith() { return binary(&Parser::term, {"+", "-"}); }
  Node shift() { return binary(&Parser::arith, {"<<", ">>"}); }
  Node bitAnd() { return binary(&Parser::shift, {"&"}); }
  Node bitXor() { return binary(&Parser::bitAnd, {"^"}); }
  Node bitOr() { return binary(&Parser::bitXor, {"|"}); }

  Node primary() {
    Node node = atom();
    for (;;) {
      if (isOp("(")) {
        (void)checkHeight(node.height + 1);
        ++p_;
        Node call{Node::CALL};
        int maxH = node.height;
        call.kids.push_back(std::move(node));   // the function, then the arguments
        while (!isOp(")")) {
          if (peek().t == Tok::NAME && isOp("=", 1)) call.keywords = true;
          if (isOp("*") || isOp("**")) throw Error("Unsupported node type: Starred");
          Node arg = expression();
          maxH = std::max(maxH, arg.height);
          call.kids.push_back(std::move(arg));
          if (isOp(",")) ++p_;
          else break;
        }
        expectOp(")");
        call.height = checkHeight(maxH + 1);
        node = std::move(call);
      } else if (isOp("[")) {
        throw Error("Unsupported node type: Subscript");
      } else if (isOp(".")) {
        throw Error("Unsupported node type: Attribute");
      } else {
        return node;
      }
    }
  }
  Node atom() {
    const Tok t = peek();
    if (t.t == Tok::NUM) { ++p_; Node n{Node::CONST}; n.v = Q::num(t.d); return n; }
    if (t.t == Tok::STR) {
      string v;
      while (peek().t == Tok::STR) { v += peek().v; ++p_; }
      Node n{Node::CONST};
      n.v = Q::str(v);
      return n;
    }
    if (t.t == Tok::KW && (t.v == "True" || t.v == "False" || t.v == "None")) {
      ++p_;
      Node n{Node::CONST};
      if (t.v != "None") n.v = Q::num(t.v == "True" ? 1 : 0);
      return n;
    }
    if (t.t == Tok::NAME) { ++p_; Node n{Node::NAME}; n.id = t.v; return n; }
    if (isOp("(")) {
      ++p_;
      if (isOp(")")) { ++p_; return Node{Node::TUPLE}; }
      Node first = expression();
      if (isOp(",")) {
        Node n{Node::TUPLE};
        int maxH = first.height;
        n.kids.push_back(std::move(first));
        while (isOp(",")) {
          ++p_;
          if (isOp(")")) break;
          Node elt = expression();
          maxH = std::max(maxH, elt.height);
          n.kids.push_back(std::move(elt));
        }
        expectOp(")");
        n.height = checkHeight(maxH + 1);
        return n;
      }
      expectOp(")");
      return first;
    }
    if (isOp("[")) {
      ++p_;
      Node n{Node::LIST};
      int maxH = 0;
      while (!isOp("]")) {
        Node elt = expression();
        maxH = std::max(maxH, elt.height);
        n.kids.push_back(std::move(elt));
        if (isOp(",")) ++p_;
        else break;
      }
      expectOp("]");
      n.height = checkHeight(maxH + 1);
      return n;
    }
    if (t.t == Tok::KW && t.v == "lambda") throw Error("Unsupported node type: Lambda");
    throw SyntaxError(t.t == Tok::END ? "invalid syntax at end of query"
                                      : "invalid syntax at '" + t.v + "'");
  }
};

// ---------------------------------------------------------------- numpy's semantics

struct Val {
  enum K { SC, ARR, LIST } k = SC;
  Q sc;
  vector<Q> arr;
  vector<Val> list;
};
inline Val scv(Q q) { Val v; v.sc = std::move(q); return v; }
inline Val arrv(vector<Q> a) { Val v; v.k = Val::ARR; v.arr = std::move(a); return v; }
inline Q qb(bool b) { return Q::num(b ? 1 : 0); }

inline bool truthy(const Q& x) {
  switch (x.t) {
    case Q::NUL: return false;
    case Q::NUM: return x.d != 0;   // NaN is truthy, as `bool(nan)` is
    case Q::STR: return !x.s.empty();
    default: return true;
  }
}

inline bool cmp(const string& op, const Q& x, const Q& y) {
  if (op == "==" || op == "!=") {
    bool eq;
    if (x.t == Q::NUL || y.t == Q::NUL) eq = x.t == y.t;
    else if (x.t != y.t) eq = false;
    else if (x.t == Q::NUM) eq = x.d == y.d;
    else if (x.t == Q::STR) eq = x.s == y.s;
    else eq = false;
    return op == "==" ? eq : !eq;
  }
  if (x.t == Q::NUL || y.t == Q::NUL || x.t != y.t || x.t == Q::OBJ) {
    throw Error("'" + op + "' not supported between these operand types");
  }
  if (x.t == Q::NUM) {
    return op == "<" ? x.d < y.d : op == "<=" ? x.d <= y.d : op == ">" ? x.d > y.d : x.d >= y.d;
  }
  return op == "<" ? x.s < y.s : op == "<=" ? x.s <= y.s : op == ">" ? x.s > y.s : x.s >= y.s;
}

inline vector<Q> scalars(const Val& v) {
  if (v.k == Val::ARR) return v.arr;
  if (v.k == Val::LIST) {
    vector<Q> out;
    for (const Val& e : v.list) out.push_back(e.k == Val::SC ? e.sc : Q::obj());
    return out;
  }
  throw Error("Argument is not iterable");
}

inline Val elementwise(const Val& a, const Val& b, const std::function<Q(const Q&, const Q&)>& f) {
  if (a.k == Val::SC && b.k == Val::SC) return scv(f(a.sc, b.sc));
  if (a.k == Val::ARR && b.k == Val::ARR) {
    if (a.arr.size() != b.arr.size()) throw Error("operands could not be broadcast together");
    vector<Q> out(a.arr.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = f(a.arr[i], b.arr[i]);
    return arrv(std::move(out));
  }
  if (a.k == Val::ARR && b.k == Val::SC) {
    vector<Q> out(a.arr.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = f(a.arr[i], b.sc);
    return arrv(std::move(out));
  }
  if (a.k == Val::SC && b.k == Val::ARR) {
    vector<Q> out(b.arr.size());
    for (size_t i = 0; i < out.size(); ++i) out[i] = f(a.sc, b.arr[i]);
    return arrv(std::move(out));
  }
  // A Python list on one side: numpy makes it an array, so it broadcasts by position.
  return elementwise(a.k == Val::LIST ? arrv(scalars(a)) : a, b.k == Val::LIST ? arrv(scalars(b)) : b, f);
}

inline vector<uint8_t> ensureBool(const Val& v, size_t n) {
  vector<uint8_t> out;
  if (v.k == Val::SC) return vector<uint8_t>(n, truthy(v.sc));
  for (const Q& q : scalars(v)) out.push_back(truthy(q));
  if (out.size() != n) {
    throw Error("Query resulted in mask of length " + std::to_string(out.size()) +
                ", but AtomArray has length " + std::to_string(n));
  }
  return out;
}

/** `String(x)` of a number, as `np.isin` sees a list's numbers once a string has made it text. */
inline string jsString(const Q& q) {
  if (q.t == Q::STR) return q.s;
  if (q.t == Q::NUL) return "null";
  if (q.t == Q::OBJ) return "[object]";
  if (std::isnan(q.d)) return "NaN";
  if (std::isinf(q.d)) return q.d > 0 ? "Infinity" : "-Infinity";
  if (q.d == std::floor(q.d) && std::fabs(q.d) < 1e21) {
    char buf[32];
    snprintf(buf, sizeof buf, "%.0f", q.d == 0 ? 0.0 : q.d);
    return buf;
  }
  return lf::toCharsShortest(q.d);
}

// ---------------------------------------------------------------- the atoms

inline vector<int> residueStarts(const atoms::AtomArray& a) {
  vector<int> s;
  for (size_t i = 0; i < a.n(); ++i) {
    if (i == 0 || a.site.chainId[i] != a.site.chainId[i - 1] || a.site.resId[i] != a.site.resId[i - 1] ||
        a.site.insCode[i] != a.site.insCode[i - 1]) {
      s.push_back((int)i);
    }
  }
  return s;
}

inline vector<int> chainStarts(const atoms::AtomArray& a) {
  vector<int> s;
  for (size_t i = 0; i < a.n(); ++i) {
    if (i == 0 || a.site.chainId[i] != a.site.chainId[i - 1] || a.site.resId[i] < a.site.resId[i - 1]) {
      s.push_back((int)i);
    }
  }
  return s;
}

inline vector<int> tokenStartsNoStop(const atoms::AtomArray& a) {
  if (a.n() == 0) return {};
  vector<int> s = atoms::tokenStarts(a);
  s.pop_back();
  return s;
}

using Reduction = std::function<Q(const vector<Q>&)>;

inline double toNumber(const Q& q) {
  if (q.t == Q::NUM) return q.d;
  if (q.t == Q::NUL) return 0;
  if (q.t == Q::STR) {
    const string t = trim(q.s);
    if (t.empty()) return 0;
    char* end = nullptr;
    const double v = strtod(t.c_str(), &end);
    return end && *end == 0 ? v : NAN;
  }
  return NAN;
}

inline const Reduction* reduction(const string& name) {
  static const std::map<string, Reduction> R = {
      {"all", [](const vector<Q>& xs) { for (const Q& x : xs) if (!truthy(x)) return qb(false); return qb(true); }},
      {"any", [](const vector<Q>& xs) { for (const Q& x : xs) if (truthy(x)) return qb(true); return qb(false); }},
      {"max", [](const vector<Q>& xs) {
        double m = -INFINITY;
        for (const Q& x : xs) {
          const double v = toNumber(x);
          if (std::isnan(v)) return Q::num(NAN);
          if (v > m) m = v;
        }
        return Q::num(m);
      }},
      {"min", [](const vector<Q>& xs) {
        double m = INFINITY;
        for (const Q& x : xs) {
          const double v = toNumber(x);
          if (std::isnan(v)) return Q::num(NAN);
          if (v < m) m = v;
        }
        return Q::num(m);
      }},
      {"sum", [](const vector<Q>& xs) { double s = 0; for (const Q& x : xs) s += toNumber(x); return Q::num(s); }},
      {"mean", [](const vector<Q>& xs) {
        if (xs.empty()) return Q::num(NAN);
        double s = 0;
        for (const Q& x : xs) s += toNumber(x);
        return Q::num(s / xs.size());
      }},
  };
  auto it = R.find(name);
  return it == R.end() ? nullptr : &it->second;
}

inline void validateSegmentStarts(const vector<int>& starts, size_t n, size_t dataSize, const char* where) {
  if (n > dataSize) throw std::out_of_range(string(where) + ": n exceeds data size");
  size_t prev = 0;
  for (size_t s = 0; s < starts.size(); ++s) {
    if (starts[s] < 0) throw std::out_of_range(string(where) + ": negative segment start");
    const size_t cur = (size_t)starts[s];
    if (cur > n) throw std::out_of_range(string(where) + ": segment start exceeds n");
    if (s > 0 && cur < prev) throw std::out_of_range(string(where) + ": segment starts must be non-decreasing");
    prev = cur;
  }
}

inline vector<Q> spreadSegments(const vector<int>& starts, size_t n, const vector<Q>& values,
                                const Reduction& reduce) {
  validateSegmentStarts(starts, n, values.size(), "spreadSegments");
  vector<Q> out(n);
  for (size_t s = 0; s < starts.size(); ++s) {
    const size_t a = (size_t)starts[s], b = s + 1 < starts.size() ? (size_t)starts[s + 1] : n;
    if (a == b) continue;
    const Q r = reduce(vector<Q>(values.begin() + (std::ptrdiff_t)a, values.begin() + (std::ptrdiff_t)b));
    for (size_t i = a; i < b; ++i) out[i] = r;
  }
  return out;
}

template <class T>
inline vector<Q> nums(const vector<T>& v) {
  vector<Q> out;
  out.reserve(v.size());
  for (const T& x : v) out.push_back(Q::num((double)x));
  return out;
}
inline vector<Q> strs(const vector<string>& v) {
  vector<Q> out;
  out.reserve(v.size());
  for (const string& x : v) out.push_back(Q::str(x));
  return out;
}

/** The annotations upstream derives on demand (`ANNOTATOR_REGISTRY`), each as atomworks does. */
inline std::optional<vector<Q>> derived(const atoms::AtomArray& a, const string& name) {
  using namespace tables;
  const size_t n = a.n();
  const vector<int>& ct = a.site.chainType;
  const vector<string>& rn = a.site.resName;
  const vector<string>& an = a.site.atomName;
  auto typeIn = [&](const std::unordered_set<int>& types) {
    vector<Q> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = qb(types.count(ct[i]));
    return out;
  };
  auto named = [&](std::initializer_list<const std::unordered_set<string>*> sets,
                   std::initializer_list<const string*> extra, int maskedType) {
    vector<Q> out(n);
    for (size_t i = 0; i < n; ++i) {
      bool hit = false;
      for (auto* s : sets) hit = hit || s->count(rn[i]);
      for (auto* e : extra) hit = hit || rn[i] == *e;
      if (maskedType >= 0) hit = hit || (rn[i] == Q_MASKED && ct[i] == maskedType);
      out[i] = qb(hit);
    }
    return out;
  };
  auto backbone = [&](const char* polymer, const std::unordered_set<string>& bb, bool inside) {
    const vector<Q> p = *derived(a, polymer);
    vector<Q> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = qb(truthy(p[i]) && (bb.count(an[i]) > 0) == inside);
    return out;
  };
  auto startsMask = [&](const vector<int>& starts) {
    vector<Q> out(n, qb(false));
    for (const int s : starts) out[s] = qb(true);
    return out;
  };
  if (name == "is_protein") return typeIn(Q_PROTEIN_CHAIN_TYPES);
  if (name == "is_nucleic_acid") return typeIn(Q_NUCLEIC_CHAIN_TYPES);
  if (name == "is_dna") return typeIn({Q_CHAIN_DNA});
  if (name == "is_rna") return typeIn({Q_CHAIN_RNA});
  if (name == "is_polymer") return typeIn(Q_POLYMER_CHAIN_TYPES);
  if (name == "is_ligand") return typeIn(Q_NON_POLYMER_CHAIN_TYPES);
  if (name == "is_standard_aa") return named({&Q_STANDARD_AA}, {}, -1);
  if (name == "is_standard_or_unknown_aa") return named({&Q_STANDARD_AA}, {&Q_UNKNOWN_AA}, -1);
  if (name == "is_standard_unknown_or_masked_aa") return named({&Q_STANDARD_AA}, {&Q_UNKNOWN_AA}, Q_CHAIN_POLYPEPTIDE_L);
  if (name == "is_standard_rna") return named({&Q_STANDARD_RNA}, {}, -1);
  if (name == "is_standard_dna") return named({&Q_STANDARD_DNA}, {}, -1);
  if (name == "is_standard_or_unknown_rna") return named({&Q_STANDARD_RNA}, {&Q_UNKNOWN_RNA}, -1);
  if (name == "is_standard_or_unknown_dna") return named({&Q_STANDARD_DNA}, {&Q_UNKNOWN_DNA}, -1);
  if (name == "is_standard_unknown_or_masked_rna") return named({&Q_STANDARD_RNA}, {&Q_UNKNOWN_RNA}, Q_CHAIN_RNA);
  if (name == "is_standard_unknown_or_masked_dna") return named({&Q_STANDARD_DNA}, {&Q_UNKNOWN_DNA}, Q_CHAIN_DNA);
  if (name == "is_protein_backbone") return backbone("is_protein", Q_PROTEIN_BACKBONE_ATOM_NAMES, true);
  if (name == "is_protein_sidechain") return backbone("is_protein", Q_PROTEIN_BACKBONE_ATOM_NAMES, false);
  if (name == "is_rna_backbone") return backbone("is_rna", Q_RNA_BACKBONE_ATOM_NAMES, true);
  if (name == "is_dna_backbone") return backbone("is_dna", Q_DNA_BACKBONE_ATOM_NAMES, true);
  if (name == "is_nucleic_acid_backbone") return backbone("is_nucleic_acid", Q_NUCLEIC_ACID_BACKBONE_ATOM_NAMES, true);
  if (name == "is_pyrimidine") return named({&Q_PYRIMIDINE_RESIDUES}, {}, -1);
  if (name == "is_purine") return named({&Q_PURINE_RESIDUES}, {}, -1);
  // Never true, because upstream's never is: `np.isin(res_name, METAL_ELEMENTS)` over a frozenset
  // matches nothing (query.js has the measurement).
  if (name == "is_metal") return vector<Q>(n, qb(false));
  if (name == "is_carbohydrate") return named({&Q_CARBOHYDRATE_NAMES}, {}, -1);
  if (name == "is_tip_atom") {
    vector<Q> out(n);
    for (size_t i = 0; i < n; ++i) {
      auto it = Q_TIP_ATOM_NAMES.find(rn[i]);
      out[i] = qb(it != Q_TIP_ATOM_NAMES.end() && it->second.count(an[i]));
    }
    return out;
  }
  if (name == "is_res_start") return startsMask(residueStarts(a));
  if (name == "is_chain_start") return startsMask(chainStarts(a));
  if (name == "is_token_start") return startsMask(tokenStartsNoStop(a));
  if (name == "token_id") {
    const vector<int> starts = tokenStartsNoStop(a);
    vector<Q> out(n);
    for (size_t t = 0; t < starts.size(); ++t) {
      const size_t b = t + 1 < starts.size() ? starts[t + 1] : n;
      for (size_t i = starts[t]; i < b; ++i) out[i] = Q::num((double)t);
    }
    return out;
  }
  if (name == "res_min_occupancy") return spreadSegments(residueStarts(a), n, nums(a.site.occupancy), *reduction("min"));
  if (name == "token_min_occupancy") return spreadSegments(tokenStartsNoStop(a), n, nums(a.site.occupancy), *reduction("min"));
  if (name == "res_has_tip_atom") return spreadSegments(residueStarts(a), n, *derived(a, "is_tip_atom"), *reduction("any"));
  if (name == "within_chain_res_idx") {
    // `get_within_group_res_idx`: a residue's ordinal within its chain (by `chain_iid` where
    // there is one), counted over residue starts.
    const vector<string>& group = a.ids.chainIid.size() == n ? a.ids.chainIid : a.site.chainId;
    vector<Q> out(n);
    std::map<string, int> seen;
    const vector<int> starts = residueStarts(a);
    for (size_t s = 0; s < starts.size(); ++s) {
      const size_t b = s + 1 < starts.size() ? starts[s + 1] : n;
      const int k = seen[group[starts[s]]]++;
      for (size_t i = starts[s]; i < b; ++i) out[i] = Q::num(k);
    }
    return out;
  }
  return std::nullopt;
}

/**
 * A name in the query's namespace: the atom array's own columns as the page's reader names them
 * (cif.js), then its annotations, then the derived ones.
 *
 * 🔴 THE NAMESPACE IS UPSTREAM'S: atomworks parses no aromatic or leaving-atom flag onto an atom,
 * names the alternate location `altloc_id` as well, and has no `b_factor` where the file had no
 * B column - each a NameError there, and one here.
 */
inline std::optional<vector<Q>> attribute(const atoms::AtomArray& a, const string& name) {
  const size_t n = a.n();
  const cif::AtomSite& s = a.site;
  if (name == "x") return nums(s.x);
  if (name == "y") return nums(s.y);
  if (name == "z") return nums(s.z);
  if (name == "b_factor") return s.noBFactorColumn ? std::nullopt : std::optional<vector<Q>>(nums(s.bFactor));
  if (name == "altloc_id" || name == "label_alt_id") return strs(s.labelAltId);
  if (name == "transformation_id") return vector<Q>(n, Q::str("1"));
  static const std::unordered_map<string, vector<string> cif::AtomSite::*> STR = {
      {"element", &cif::AtomSite::element}, {"atom_name", &cif::AtomSite::atomName},
      {"res_name", &cif::AtomSite::resName}, {"chain_id", &cif::AtomSite::chainId},
      {"ins_code", &cif::AtomSite::insCode}, {"chem_comp_type", &cif::AtomSite::chemCompType}};
  static const std::unordered_map<string, vector<int> cif::AtomSite::*> INT = {
      {"label_entity_id", &cif::AtomSite::labelEntityId}, {"res_id", &cif::AtomSite::resId},
      {"auth_seq_id", &cif::AtomSite::authSeqId}, {"charge", &cif::AtomSite::charge},
      {"chain_type", &cif::AtomSite::chainType}, {"atomic_number", &cif::AtomSite::atomicNumber}};
  if (auto it = STR.find(name); it != STR.end() && (s.*(it->second)).size() == n) return strs(s.*(it->second));
  if (auto it = INT.find(name); it != INT.end() && (s.*(it->second)).size() == n) return nums(s.*(it->second));
  if (name == "occupancy") return nums(s.occupancy);
  if (name == "hetero") return nums(s.hetero);
  if (name == "is_polymer" && s.isPolymer.size() == n) return nums(s.isPolymer);
  // `addGlobalAtomIdAnnotation` replaces the file's ids with 0..n-1 once it has run.
  if (name == "atom_id") return a.atomId.size() == n ? nums(a.atomId) : nums(s.atomId);
  static const std::unordered_map<string, vector<string> cif::Ids::*> ISTR = {
      {"pn_unit_id", &cif::Ids::pnUnitId}, {"chain_iid", &cif::Ids::chainIid},
      {"pn_unit_iid", &cif::Ids::pnUnitIid}};
  static const std::unordered_map<string, vector<int> cif::Ids::*> IINT = {
      {"molecule_id", &cif::Ids::moleculeId}, {"chain_entity", &cif::Ids::chainEntity},
      {"pn_unit_entity", &cif::Ids::pnUnitEntity}, {"molecule_entity", &cif::Ids::moleculeEntity},
      {"molecule_iid", &cif::Ids::moleculeIid}};
  if (auto it = ISTR.find(name); it != ISTR.end() && (a.ids.*(it->second)).size() == n) return strs(a.ids.*(it->second));
  if (auto it = IINT.find(name); it != IINT.end() && (a.ids.*(it->second)).size() == n) return nums(a.ids.*(it->second));
  // The columns the pipeline's own stages attach, once they have.
  static const std::unordered_map<string, vector<uint8_t> atoms::AtomArray::*> FLAGS = {
      {"is_protein", &atoms::AtomArray::isProtein}, {"is_rna", &atoms::AtomArray::isRna},
      {"is_dna", &atoms::AtomArray::isDna}, {"is_nucleic_acid", &atoms::AtomArray::isNucleicAcid},
      {"is_protein_backbone", &atoms::AtomArray::isProteinBackbone},
      {"is_rna_backbone", &atoms::AtomArray::isRnaBackbone},
      {"is_dna_backbone", &atoms::AtomArray::isDnaBackbone},
      {"is_nucleic_acid_backbone", &atoms::AtomArray::isNucleicAcidBackbone},
      {"is_standard_aa", &atoms::AtomArray::isStandardAa},
      {"is_standard_or_unknown_aa", &atoms::AtomArray::isStandardOrUnknownAa},
      {"is_standard_unknown_or_masked_aa", &atoms::AtomArray::isStandardUnknownOrMaskedAa},
      {"is_standard_rna", &atoms::AtomArray::isStandardRna},
      {"is_standard_or_unknown_rna", &atoms::AtomArray::isStandardOrUnknownRna},
      {"is_standard_unknown_or_masked_rna", &atoms::AtomArray::isStandardUnknownOrMaskedRna},
      {"is_standard_dna", &atoms::AtomArray::isStandardDna},
      {"is_standard_or_unknown_dna", &atoms::AtomArray::isStandardOrUnknownDna},
      {"is_standard_unknown_or_masked_dna", &atoms::AtomArray::isStandardUnknownOrMaskedDna},
      {"atomize", &atoms::AtomArray::atomize},
      {"is_covalent_modification", &atoms::AtomArray::isCovalentModification},
      {"is_unindexed_source", &atoms::AtomArray::isUnindexedSource},
      {"supports_local_latent", &atoms::AtomArray::supportsLocalLatent}};
  static const std::unordered_map<string, vector<int> atoms::AtomArray::*> STAGE = {
      {"token_id", &atoms::AtomArray::tokenId},
      {"within_chain_source_res_idx", &atoms::AtomArray::withinChainSourceResIdx},
      {"insertion_source_idx", &atoms::AtomArray::insertionSourceIdx}};
  if (auto it = FLAGS.find(name); it != FLAGS.end() && (a.*(it->second)).size() == n && n) return nums(a.*(it->second));
  if (auto it = STAGE.find(name); it != STAGE.end() && (a.*(it->second)).size() == n && n) return nums(a.*(it->second));
  if (auto it = a.ann.ints.find(name); it != a.ann.ints.end() && it->second.size() == n) return nums(it->second);
  if (auto it = a.ann.strings.find(name); it != a.ann.strings.end() && it->second.size() == n) return strs(it->second);
  if (auto it = a.ann.floats.find(name); it != a.ann.floats.end()) {
    if (it->second.size() == n) return nums(it->second);
    if (n && it->second.size() == n * 3) return vector<Q>(n, Q::obj());   // a coordinate triple
  }
  return derived(a, name);
}

// ---------------------------------------------------------------- `sa_mask(...)`

struct Resolved {
  string fullName, dtype;
  Q def;
};

/** `resolveConditionSpec`: the registry, then each standard residue's sequence-probability names. */
inline Resolved resolve(const string& name) {
  auto it = tables::CONDITION_REGISTRY.find(name);
  if (it != tables::CONDITION_REGISTRY.end()) {
    const auto& c = it->second;
    Resolved r{c.fullName, c.dtype, Q::obj()};
    if (c.defaultIsNum) r.def = Q::num(c.defaultNum);
    else if (c.defaultIsStr) r.def = Q::str(c.defaultStr);
    return r;
  }
  for (const string token : tables::STANDARD_POLYMER_RESIDUES) {
    const string full = "condition_sequence-probability-" + token + "_1_residue";
    if (name == "C_SEQ_PROB_" + token || name == "sequence-probability-" + token || name == full) {
      return {full, "float", Q::num(NAN)};
    }
  }
  throw Error("Unrecognized Condition/StandardAnnotation name: " + name);
}

/** Each condition's presence mask, as its own `mask_from_annotation` defines it upstream. */
inline vector<Q> saMask(const atoms::AtomArray& a, const string& name) {
  const Resolved spec = resolve(name);
  if (spec.dtype == "twobody") {
    throw Error("sa_mask('" + name + "') requires a one-body standard annotation, but `" +
                spec.fullName + "` is 2-body and has no per-atom mask.");
  }
  const size_t n = a.n();
  const string& f = spec.fullName;
  vector<Q> out(n);
  if (f == "condition_coordinate_1_atom" || f == "condition_InternalCoordinate_1_atom" ||
      f == "condition_ChainCentroid_1_atom") {
    auto it = a.ann.floats.find(f);
    const bool have = it != a.ann.floats.end() && it->second.size() == n * 3;
    for (size_t i = 0; i < n; ++i) {
      out[i] = qb(have && (std::isfinite(it->second[i * 3]) || std::isfinite(it->second[i * 3 + 1]) ||
                           std::isfinite(it->second[i * 3 + 2])));
    }
    return out;
  }
  std::optional<vector<Q>> values;
  if (auto it = a.ann.ints.find(f); it != a.ann.ints.end() && it->second.size() == n) values = nums(it->second);
  else if (auto it = a.ann.strings.find(f); it != a.ann.strings.end() && it->second.size() == n) values = strs(it->second);
  else if (auto it = a.ann.floats.find(f); it != a.ann.floats.end() && it->second.size() == n) values = nums(it->second);
  Q def = spec.def;
  std::function<bool(const Q&)> mask;
  auto differs = [](const Q& d) { return [d](const Q& v) { return !cmp("==", v, d); }; };
  if (f == "condition_CoordinateGroup_1_atom" || f == "condition_index-group_1_token") {
    mask = [](const Q&) { return true; };
  } else if (f == "condition_sequence_1_residue") {
    def = Q::str(tables::Q_MASKED);
    mask = differs(def);
  } else if (f == "condition_cath-label_1_residue") {
    def = Q::str("x.x.x.x");
    mask = differs(def);
  } else if (f == "annotation_src-component_1_atom") {
    def = Q::str(".");
    mask = differs(def);
  } else if (f == "annotation_expsegmin_1_residue" || f == "annotation_expsegmax_1_residue") {
    def = Q::num(-1);
    mask = differs(def);
  } else if (f.rfind("condition_sequence-probability-", 0) == 0) {
    def = Q::num(NAN);
    mask = [](const Q& v) { return !(v.t == Q::NUM && std::isnan(v.d)); };
  } else if (spec.dtype == "bool") {
    mask = [](const Q& v) { return truthy(v); };
  } else {
    mask = differs(def);
  }
  for (size_t i = 0; i < n; ++i) out[i] = qb(mask(values ? (*values)[i] : def));
  return out;
}

// ---------------------------------------------------------------- `sel('...')`

struct Field {
  bool star = false;
  bool isRange = false;
  string s;
  long long id = 0;
  long long hi = 0;
};

inline Field scalarField(const string& value, bool isResId) {
  Field f;
  if (!isResId) { f.s = value; return f; }
  // Python's `int()`: optional sign, digits (with underscores between them), surrounding space.
  string t = trim(value), digits;
  size_t k = 0;
  if (k < t.size() && (t[k] == '+' || t[k] == '-')) {
    if (t[k] == '-') digits += '-';
    ++k;
  }
  bool ok = k < t.size() && isdigit((unsigned char)t[k]);
  for (; ok && k < t.size(); ++k) {
    if (isdigit((unsigned char)t[k])) digits += t[k];
    else if (t[k] == '_' && k + 1 < t.size() && isdigit((unsigned char)t[k + 1]) && isdigit((unsigned char)t[k - 1])) continue;
    else ok = false;
  }
  if (!ok) {
    throw Error("Invalid res_id '" + value + "': ranges must be wrapped in brackets, e.g. '[5-10]'.");
  }
  long long val = 0;
  const auto [ptr, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), val);
  if (ec != std::errc{} || ptr != digits.data() + digits.size()) {
    throw Error("res_id out of range: '" + value + "'");
  }
  f.id = val;
  return f;
}

inline vector<Field> parseField(const string& raw, bool isResId) {
  const string v = trim(raw);
  if (v == "*" || v.empty()) return {Field{true}};
  if (v.find('[') != string::npos || v.find(']') != string::npos) {
    if (!(v.front() == '[' && v.back() == ']')) throw Error("Malformed bracket list in selection field: '" + v + "'");
    vector<string> items;
    {
      string buf;
      for (const char c : v.substr(1, v.size() - 2)) {
        if (c == ',') { items.push_back(trim(buf)); buf.clear(); } else { buf += c; }
      }
      items.push_back(trim(buf));
    }
    items.erase(std::remove(items.begin(), items.end(), string()), items.end());
    if (items.empty()) throw Error("Empty bracket list in selection field: '" + v + "'");
    vector<Field> out;
    for (const string& item : items) {
      if (item == "*") { out.push_back(Field{true}); continue; }
      if (isResId) {
        // `^(-?\d+)-(-?\d+)$`: a range, which may count down.
        size_t at = item[0] == '-' ? 1 : 0;
        const size_t lo0 = at;
        while (at < item.size() && isdigit((unsigned char)item[at])) ++at;
        if (at > lo0 && at < item.size() && item[at] == '-') {
          size_t hi = at + 1;
          if (hi < item.size() && item[hi] == '-') ++hi;
          const size_t hi0 = hi;
          while (hi < item.size() && isdigit((unsigned char)item[hi])) ++hi;
          if (hi > hi0 && hi == item.size()) {
            auto parseBound = [&](const string& text) {
              long long val = 0;
              const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), val);
              if (ec != std::errc{} || ptr != text.data() + text.size())
                throw Error("res_id range bound out of range: '" + text + "'");
              return val;
            };
            const long long s = parseBound(item.substr(0, at));
            const long long e = parseBound(item.substr(at + 1));
            Field f;
            f.isRange = true;
            f.id = std::min(s, e);
            f.hi = std::max(s, e);
            out.push_back(f);
            continue;
          }
        }
      }
      out.push_back(scalarField(item, isResId));
    }
    return out;
  }
  return {scalarField(v, isResId)};
}

/** `AtomSelectionStack.from_query(...).get_mask(raise_on_empty=False)` as flat 0/1 bytes. */
inline vector<uint8_t> pathMaskBool(const atoms::AtomArray& a, const string& query) {
  const size_t n = a.n();
  vector<uint8_t> out(n, 0);
  const auto& chainIds = a.site.chainId;
  const auto& resNamesCol = a.site.resName;
  const auto& resIdsCol = a.site.resId;
  const auto& atomNamesCol = a.site.atomName;

  vector<string> tokens;
  {
    string buf;
    int depth = 0;
    for (const char ch : query) {
      if (ch == '[') ++depth;
      else if (ch == ']') --depth;
      if (ch == ',' && depth == 0) { tokens.push_back(buf); buf.clear(); } else { buf += ch; }
    }
    tokens.push_back(buf);
  }
  auto hasStar = [](const vector<Field>& fs) {
    for (const Field& f : fs) if (f.star) return true;
    return false;
  };
  struct StrMatcher {
    bool any = false;
    string single;
    vector<string> small;
    std::unordered_set<std::string_view> large;
    void init(const vector<Field>& fs, bool star) {
      any = star;
      if (any) return;
      small.reserve(fs.size());
      for (const Field& f : fs) {
        if (std::find(small.begin(), small.end(), f.s) == small.end()) small.push_back(f.s);
      }
      if (small.size() == 1) {
        single = small[0];
      } else if (small.size() > 6) {
        large.reserve(small.size() * 2);
        for (const string& s : small) large.insert(s);
      }
    }
    bool empty() const { return !any && small.empty(); }
    bool match(const string& s) const {
      if (any) return true;
      if (small.size() == 1) return s == single;
      if (!large.empty()) return large.count(s) > 0;
      for (const string& v : small) if (s == v) return true;
      return false;
    }
  };
  struct ParsedToken {
    StrMatcher chains, resNames, atomNames;
    bool anyResId = false;
    bool oneResIdExact = false;
    long long exactResId = 0;
    vector<std::pair<long long, long long>> resIntervals;
    bool matchResId(long long rid) const {
      if (anyResId) return true;
      if (oneResIdExact) return rid == exactResId;
      if (resIntervals.size() == 1) return rid >= resIntervals[0].first && rid <= resIntervals[0].second;
      size_t lo = 0, hi = resIntervals.size();
      while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1);
        if (resIntervals[mid].second < rid) lo = mid + 1;
        else hi = mid;
      }
      return lo < resIntervals.size() && rid >= resIntervals[lo].first && rid <= resIntervals[lo].second;
    }
  };

  bool allSet = false;
  vector<ParsedToken> active;
  active.reserve(tokens.size());
  for (string token : tokens) {
    token = trim(token);
    if (token.empty()) continue;
    vector<string> parts;
    {
      size_t from = 0;
      while (true) {
        const size_t slash = token.find('/', from);
        parts.push_back(token.substr(from, slash == string::npos ? string::npos : slash - from));
        if (slash == string::npos) break;
        from = slash + 1;
      }
    }
    while (parts.size() < 5) parts.push_back("*");
    const vector<Field> chains = parseField(parts[0], false), resNames = parseField(parts[1], false),
                        resIds = parseField(parts[2], true), atomNames = parseField(parts[3], false),
                        trans = parseField(parts[4], false);
    if (allSet) continue;
    // `transformation_id` is "1" throughout: this port expands no assembly.
    bool transOk = false;
    for (const Field& f : trans) {
      if (f.star || f.s == "1") { transOk = true; break; }
    }
    if (!transOk) continue;

    const bool anyChain = hasStar(chains), anyResName = hasStar(resNames),
               anyResId = hasStar(resIds), anyAtom = hasStar(atomNames);
    if (anyChain && anyResName && anyResId && anyAtom) {
      allSet = true;
      continue;
    }
    ParsedToken pt;
    pt.chains.init(chains, anyChain);
    pt.resNames.init(resNames, anyResName);
    pt.atomNames.init(atomNames, anyAtom);
    if (pt.chains.empty() || pt.resNames.empty() || pt.atomNames.empty()) continue;
    pt.anyResId = anyResId;
    if (!anyResId) {
      vector<std::pair<long long, long long>> ivs;
      ivs.reserve(resIds.size());
      for (const Field& f : resIds) {
        if (f.isRange) {
          if (f.id <= f.hi) ivs.emplace_back(f.id, f.hi);
        } else {
          ivs.emplace_back(f.id, f.id);
        }
      }
      if (ivs.empty()) continue;
      std::sort(ivs.begin(), ivs.end());
      pt.resIntervals.reserve(ivs.size());
      for (const auto& iv : ivs) {
        if (!pt.resIntervals.empty()) {
          auto& prev = pt.resIntervals.back();
          if (prev.second == std::numeric_limits<long long>::max() || iv.first <= prev.second + 1) {
            if (iv.second > prev.second) prev.second = iv.second;
            continue;
          }
        }
        pt.resIntervals.push_back(iv);
      }
      if (pt.resIntervals.size() == 1 && pt.resIntervals[0].first == pt.resIntervals[0].second) {
        pt.oneResIdExact = true;
        pt.exactResId = pt.resIntervals[0].first;
      }
    }
    active.push_back(std::move(pt));
  }

  if (allSet) {
    std::fill(out.begin(), out.end(), (uint8_t)1);
    return out;
  }
  if (active.empty() || n == 0) return out;

  // Fast path: single active token with residue-run coalescing (no hash-table overhead).
  if (active.size() == 1) {
    const ParsedToken& pt = active[0];
    if (pt.chains.any && pt.resNames.any && pt.anyResId) {
      for (size_t i = 0; i < n; ++i) {
        if (pt.atomNames.match(atomNamesCol[i])) out[i] = 1;
      }
      return out;
    }
    for (size_t i = 0; i < n;) {
      const string& curChain = chainIds[i];
      const string& curResName = resNamesCol[i];
      const int curResId = resIdsCol[i];
      size_t runEnd = i + 1;
      while (runEnd < n && resIdsCol[runEnd] == curResId &&
             chainIds[runEnd] == curChain && resNamesCol[runEnd] == curResName) {
        ++runEnd;
      }
      if (pt.chains.match(curChain) && pt.matchResId((long long)curResId) && pt.resNames.match(curResName)) {
        if (pt.atomNames.any) {
          std::memset(out.data() + i, 1, runEnd - i);
        } else {
          for (size_t j = i; j < runEnd; ++j) {
            if (pt.atomNames.match(atomNamesCol[j])) out[j] = 1;
          }
        }
      }
      i = runEnd;
    }
    return out;
  }

  // Multi-token path: index tokens by chain and exact (chain, resId) for O(N) single-pass evaluation.
  vector<uint32_t> wildChainGeneral;
  std::unordered_map<long long, vector<uint32_t>> wildChainExactRes;
  struct ChainBucket {
    vector<uint32_t> general;
    std::unordered_map<long long, vector<uint32_t>> exactRes;
  };
  std::unordered_map<std::string_view, ChainBucket> byChain;
  byChain.reserve(active.size());
  for (uint32_t idx = 0; idx < (uint32_t)active.size(); ++idx) {
    const ParsedToken& pt = active[idx];
    if (pt.chains.any) {
      if (pt.oneResIdExact) wildChainExactRes[pt.exactResId].push_back(idx);
      else wildChainGeneral.push_back(idx);
    } else {
      for (const string& c : pt.chains.small) {
        ChainBucket& cb = byChain[c];
        if (pt.oneResIdExact) cb.exactRes[pt.exactResId].push_back(idx);
        else cb.general.push_back(idx);
      }
    }
  }

  vector<uint32_t> matchedAtomToks;
  matchedAtomToks.reserve(16);
  const string* cachedChainPtr = nullptr;
  const ChainBucket* cachedBucket = nullptr;
  for (size_t i = 0; i < n;) {
    const string& curChain = chainIds[i];
    const string& curResName = resNamesCol[i];
    const int curResId = resIdsCol[i];
    const long long rid = (long long)curResId;
    size_t runEnd = i + 1;
    while (runEnd < n && resIdsCol[runEnd] == curResId &&
           chainIds[runEnd] == curChain && resNamesCol[runEnd] == curResName) {
      ++runEnd;
    }
    if (!cachedChainPtr || *cachedChainPtr != curChain) {
      cachedChainPtr = &curChain;
      auto it = byChain.find(curChain);
      cachedBucket = (it == byChain.end()) ? nullptr : &it->second;
    }
    bool allAtoms = false;
    matchedAtomToks.clear();
    auto checkList = [&](const vector<uint32_t>& idxs, bool checkResId) {
      for (const uint32_t tidx : idxs) {
        const ParsedToken& pt = active[tidx];
        if (checkResId && !pt.matchResId(rid)) continue;
        if (!pt.resNames.match(curResName)) continue;
        if (pt.atomNames.any) { allAtoms = true; return; }
        matchedAtomToks.push_back(tidx);
      }
    };
    if (cachedBucket) {
      if (!cachedBucket->exactRes.empty()) {
        auto eit = cachedBucket->exactRes.find(rid);
        if (eit != cachedBucket->exactRes.end()) checkList(eit->second, false);
      }
      if (!allAtoms && !cachedBucket->general.empty()) checkList(cachedBucket->general, true);
    }
    if (!allAtoms && !wildChainExactRes.empty()) {
      auto wit = wildChainExactRes.find(rid);
      if (wit != wildChainExactRes.end()) checkList(wit->second, false);
    }
    if (!allAtoms && !wildChainGeneral.empty()) checkList(wildChainGeneral, true);

    if (allAtoms) {
      std::memset(out.data() + i, 1, runEnd - i);
    } else if (!matchedAtomToks.empty()) {
      for (size_t j = i; j < runEnd; ++j) {
        const string& an = atomNamesCol[j];
        for (const uint32_t tidx : matchedAtomToks) {
          if (active[tidx].atomNames.match(an)) { out[j] = 1; break; }
        }
      }
    }
    i = runEnd;
  }
  return out;
}

/** `AtomSelectionStack.from_query(...).get_mask(raise_on_empty=False)`. */
inline vector<Q> pathMask(const atoms::AtomArray& a, const string& query) {
  const vector<uint8_t> m = pathMaskBool(a, query);
  vector<Q> mask(m.size());
  for (size_t i = 0; i < m.size(); ++i) mask[i] = qb(m[i] != 0);
  return mask;
}

// ---------------------------------------------------------------- fast typed internal evaluator

namespace detail {

struct FastVal {
  enum K {
    SC,
    BOOL_ARR,
    INT_ARR,
    DBL_ARR,
    BOOL_REF,
    INT_REF,
    DBL_REF,
    STR_REF,
    STR_CONST,
    Q_ARR,
    LIST
  } k = SC;
  Q sc;
  vector<uint8_t> bArr;
  vector<int> iArr;
  vector<double> dArr;
  vector<Q> qArr;
  const vector<uint8_t>* bRef = nullptr;
  const vector<int>* iRef = nullptr;
  const vector<double>* dRef = nullptr;
  const vector<string>* sRef = nullptr;
  string sConst;
  size_t nConst = 0;
  vector<FastVal> list;

  static FastVal scalar(Q q) { FastVal v; v.k = SC; v.sc = std::move(q); return v; }
  static FastVal boolArr(vector<uint8_t> a) { FastVal v; v.k = BOOL_ARR; v.bArr = std::move(a); return v; }
  static FastVal intArr(vector<int> a) { FastVal v; v.k = INT_ARR; v.iArr = std::move(a); return v; }
  static FastVal dblArr(vector<double> a) { FastVal v; v.k = DBL_ARR; v.dArr = std::move(a); return v; }
  static FastVal boolRef(const vector<uint8_t>* p) { FastVal v; v.k = BOOL_REF; v.bRef = p; return v; }
  static FastVal intRef(const vector<int>* p) { FastVal v; v.k = INT_REF; v.iRef = p; return v; }
  static FastVal dblRef(const vector<double>* p) { FastVal v; v.k = DBL_REF; v.dRef = p; return v; }
  static FastVal strRef(const vector<string>* p) { FastVal v; v.k = STR_REF; v.sRef = p; return v; }
  static FastVal strConst(string s, size_t n) { FastVal v; v.k = STR_CONST; v.sConst = std::move(s); v.nConst = n; return v; }
  static FastVal qVec(vector<Q> a) { FastVal v; v.k = Q_ARR; v.qArr = std::move(a); return v; }

  bool isArr() const { return k != SC && k != LIST; }
  bool isNumArr() const {
    return k == BOOL_ARR || k == INT_ARR || k == DBL_ARR || k == BOOL_REF || k == INT_REF || k == DBL_REF;
  }
  bool isStrArr() const { return k == STR_REF || k == STR_CONST; }
  size_t arrLen() const {
    switch (k) {
      case BOOL_ARR: return bArr.size();
      case INT_ARR: return iArr.size();
      case DBL_ARR: return dArr.size();
      case BOOL_REF: return bRef->size();
      case INT_REF: return iRef->size();
      case DBL_REF: return dRef->size();
      case STR_REF: return sRef->size();
      case STR_CONST: return nConst;
      case Q_ARR: return qArr.size();
      default: return 0;
    }
  }
  double numAt(size_t i) const {
    switch (k) {
      case BOOL_ARR: return (double)bArr[i];
      case INT_ARR: return (double)iArr[i];
      case DBL_ARR: return dArr[i];
      case BOOL_REF: return (double)(*bRef)[i];
      case INT_REF: return (double)(*iRef)[i];
      case DBL_REF: return (*dRef)[i];
      default: return 0.0;
    }
  }
};

inline vector<Q> toQVec(const FastVal& v) {
  switch (v.k) {
    case FastVal::BOOL_ARR: return nums(v.bArr);
    case FastVal::INT_ARR: return nums(v.iArr);
    case FastVal::DBL_ARR: return nums(v.dArr);
    case FastVal::BOOL_REF: return nums(*v.bRef);
    case FastVal::INT_REF: return nums(*v.iRef);
    case FastVal::DBL_REF: return nums(*v.dRef);
    case FastVal::STR_REF: return strs(*v.sRef);
    case FastVal::STR_CONST: return vector<Q>(v.nConst, Q::str(v.sConst));
    case FastVal::Q_ARR: return v.qArr;
    case FastVal::LIST: {
      vector<Q> out;
      out.reserve(v.list.size());
      for (const FastVal& e : v.list) out.push_back(e.k == FastVal::SC ? e.sc : Q::obj());
      return out;
    }
    case FastVal::SC:
      throw Error("Argument is not iterable");
  }
  throw Error("Argument is not iterable");
}

inline Val toPublicVal(const FastVal& v) {
  if (v.k == FastVal::SC) return scv(v.sc);
  if (v.k == FastVal::LIST) {
    Val out;
    out.k = Val::LIST;
    out.list.reserve(v.list.size());
    for (const FastVal& e : v.list) out.list.push_back(toPublicVal(e));
    return out;
  }
  return arrv(toQVec(v));
}

inline vector<uint8_t> ensureBoolFast(const FastVal& v, size_t n) {
  auto checkLen = [&](size_t len) {
    if (len != n) {
      throw Error("Query resulted in mask of length " + std::to_string(len) +
                  ", but AtomArray has length " + std::to_string(n));
    }
  };
  switch (v.k) {
    case FastVal::SC:
      return vector<uint8_t>(n, truthy(v.sc) ? 1 : 0);
    case FastVal::BOOL_ARR: {
      checkLen(v.bArr.size());
      vector<uint8_t> out(n);
      for (size_t i = 0; i < n; ++i) out[i] = v.bArr[i] != 0 ? 1 : 0;
      return out;
    }
    case FastVal::BOOL_REF: {
      checkLen(v.bRef->size());
      vector<uint8_t> out(n);
      const auto& p = *v.bRef;
      for (size_t i = 0; i < n; ++i) out[i] = p[i] != 0 ? 1 : 0;
      return out;
    }
    case FastVal::INT_ARR: {
      checkLen(v.iArr.size());
      vector<uint8_t> out(n);
      for (size_t i = 0; i < n; ++i) out[i] = v.iArr[i] != 0 ? 1 : 0;
      return out;
    }
    case FastVal::INT_REF: {
      checkLen(v.iRef->size());
      vector<uint8_t> out(n);
      const auto& p = *v.iRef;
      for (size_t i = 0; i < n; ++i) out[i] = p[i] != 0 ? 1 : 0;
      return out;
    }
    case FastVal::DBL_ARR: {
      checkLen(v.dArr.size());
      vector<uint8_t> out(n);
      for (size_t i = 0; i < n; ++i) out[i] = v.dArr[i] != 0.0 ? 1 : 0;
      return out;
    }
    case FastVal::DBL_REF: {
      checkLen(v.dRef->size());
      vector<uint8_t> out(n);
      const auto& p = *v.dRef;
      for (size_t i = 0; i < n; ++i) out[i] = p[i] != 0.0 ? 1 : 0;
      return out;
    }
    case FastVal::STR_REF: {
      checkLen(v.sRef->size());
      vector<uint8_t> out(n);
      const auto& p = *v.sRef;
      for (size_t i = 0; i < n; ++i) out[i] = !p[i].empty() ? 1 : 0;
      return out;
    }
    case FastVal::STR_CONST:
      checkLen(v.nConst);
      return vector<uint8_t>(n, !v.sConst.empty() ? 1 : 0);
    case FastVal::Q_ARR: {
      checkLen(v.qArr.size());
      vector<uint8_t> out(n);
      for (size_t i = 0; i < n; ++i) out[i] = truthy(v.qArr[i]) ? 1 : 0;
      return out;
    }
    case FastVal::LIST: {
      checkLen(v.list.size());
      vector<uint8_t> out(n);
      for (size_t i = 0; i < n; ++i) out[i] = (v.list[i].k == FastVal::SC ? truthy(v.list[i].sc) : true) ? 1 : 0;
      return out;
    }
  }
  return {};
}

inline vector<uint8_t> ensureBoolMove(FastVal&& v, size_t n) {
  if (v.k == FastVal::BOOL_ARR) {
    if (v.bArr.size() != n) {
      throw Error("Query resulted in mask of length " + std::to_string(v.bArr.size()) +
                  ", but AtomArray has length " + std::to_string(n));
    }
    return std::move(v.bArr);
  }
  return ensureBoolFast(v, n);
}

inline vector<uint8_t> saMaskBool(const atoms::AtomArray& a, const string& name) {
  const Resolved spec = resolve(name);
  if (spec.dtype == "twobody") {
    throw Error("sa_mask('" + name + "') requires a one-body standard annotation, but `" +
                spec.fullName + "` is 2-body and has no per-atom mask.");
  }
  const size_t n = a.n();
  const string& f = spec.fullName;
  vector<uint8_t> out(n, 0);
  if (f == "condition_coordinate_1_atom" || f == "condition_InternalCoordinate_1_atom" ||
      f == "condition_ChainCentroid_1_atom") {
    auto it = a.ann.floats.find(f);
    if (it != a.ann.floats.end() && it->second.size() == n * 3) {
      const auto& v = it->second;
      for (size_t i = 0; i < n; ++i) {
        out[i] = (std::isfinite(v[i * 3]) || std::isfinite(v[i * 3 + 1]) || std::isfinite(v[i * 3 + 2])) ? 1 : 0;
      }
    }
    return out;
  }
  if (f == "condition_CoordinateGroup_1_atom" || f == "condition_index-group_1_token") {
    std::fill(out.begin(), out.end(), (uint8_t)1);
    return out;
  }
  const vector<int>* iCol = nullptr;
  const vector<string>* sCol = nullptr;
  const vector<double>* fCol = nullptr;
  if (auto it = a.ann.ints.find(f); it != a.ann.ints.end() && it->second.size() == n) iCol = &it->second;
  else if (auto it = a.ann.strings.find(f); it != a.ann.strings.end() && it->second.size() == n) sCol = &it->second;
  else if (auto it = a.ann.floats.find(f); it != a.ann.floats.end() && it->second.size() == n) fCol = &it->second;

  Q def = spec.def;
  bool isSeqProb = false, isBool = false;
  if (f == "condition_sequence_1_residue") def = Q::str(tables::Q_MASKED);
  else if (f == "condition_cath-label_1_residue") def = Q::str("x.x.x.x");
  else if (f == "annotation_src-component_1_atom") def = Q::str(".");
  else if (f == "annotation_expsegmin_1_residue" || f == "annotation_expsegmax_1_residue") def = Q::num(-1);
  else if (f.rfind("condition_sequence-probability-", 0) == 0) { def = Q::num(NAN); isSeqProb = true; }
  else if (spec.dtype == "bool") isBool = true;

  if (!iCol && !sCol && !fCol) {
    bool hit = false;
    if (isSeqProb) hit = !(def.t == Q::NUM && std::isnan(def.d));
    else if (isBool) hit = truthy(def);
    else hit = !cmp("==", def, def);
    if (hit) std::fill(out.begin(), out.end(), (uint8_t)1);
    return out;
  }
  if (isSeqProb) {
    if (fCol) {
      for (size_t i = 0; i < n; ++i) out[i] = !std::isnan((*fCol)[i]) ? 1 : 0;
    } else {
      std::fill(out.begin(), out.end(), (uint8_t)1);
    }
    return out;
  }
  if (isBool) {
    if (iCol) { for (size_t i = 0; i < n; ++i) out[i] = (*iCol)[i] != 0 ? 1 : 0; }
    else if (fCol) { for (size_t i = 0; i < n; ++i) out[i] = (*fCol)[i] != 0.0 ? 1 : 0; }
    else { for (size_t i = 0; i < n; ++i) out[i] = !(*sCol)[i].empty() ? 1 : 0; }
    return out;
  }
  // differs(def)
  if (iCol) {
    if (def.t != Q::NUM) std::fill(out.begin(), out.end(), (uint8_t)1);
    else for (size_t i = 0; i < n; ++i) out[i] = ((double)(*iCol)[i] != def.d) ? 1 : 0;
  } else if (fCol) {
    if (def.t != Q::NUM) std::fill(out.begin(), out.end(), (uint8_t)1);
    else for (size_t i = 0; i < n; ++i) out[i] = ((*fCol)[i] != def.d) ? 1 : 0;
  } else {
    if (def.t != Q::STR) std::fill(out.begin(), out.end(), (uint8_t)1);
    else for (size_t i = 0; i < n; ++i) out[i] = ((*sCol)[i] != def.s) ? 1 : 0;
  }
  return out;
}

inline vector<double> spreadMinDouble(const vector<int>& starts, size_t n, const vector<double>& v) {
  validateSegmentStarts(starts, n, v.size(), "spreadMinDouble");
  vector<double> out(n);
  for (size_t s = 0; s < starts.size(); ++s) {
    const size_t lo = (size_t)starts[s], hi = s + 1 < starts.size() ? (size_t)starts[s + 1] : n;
    if (lo == hi) continue;
    double m = INFINITY;
    for (size_t i = lo; i < hi; ++i) {
      const double x = v[i];
      if (std::isnan(x)) { m = NAN; break; }
      if (x < m) m = x;
    }
    for (size_t i = lo; i < hi; ++i) out[i] = m;
  }
  return out;
}

inline std::optional<FastVal> derivedFast(const atoms::AtomArray& a, const string& name) {
  using namespace tables;
  const size_t n = a.n();
  const vector<int>& ct = a.site.chainType;
  const vector<string>& rn = a.site.resName;
  const vector<string>& an = a.site.atomName;
  auto makeTypeMask = [](const std::unordered_set<int>& types, uint64_t& mask) -> bool {
    mask = 0;
    for (int t : types) {
      if (t < 0 || t >= 64) return false;
      mask |= (1ULL << (unsigned)t);
    }
    return true;
  };
  auto typeIn = [&](const std::unordered_set<int>& types) {
    vector<uint8_t> out(n);
    uint64_t mask = 0;
    if (makeTypeMask(types, mask)) {
      for (size_t i = 0; i < n; ++i) {
        const unsigned t = (unsigned)ct[i];
        out[i] = (t < 64u && ((mask >> t) & 1ULL)) ? 1 : 0;
      }
    } else {
      for (size_t i = 0; i < n; ++i) out[i] = types.count(ct[i]) ? 1 : 0;
    }
    return FastVal::boolArr(std::move(out));
  };
  auto typeEq = [&](int t) {
    vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = ct[i] == t ? 1 : 0;
    return FastVal::boolArr(std::move(out));
  };
  auto named = [&](std::initializer_list<const std::unordered_set<string>*> sets,
                   std::initializer_list<const string*> extra, int maskedType) {
    vector<uint8_t> out(n);
    const string* prevRn = nullptr;
    int prevCt = 0;
    uint8_t prevHit = 0;
    for (size_t i = 0; i < n; ++i) {
      const string& curRn = rn[i];
      const int curCt = ct[i];
      if (prevRn && *prevRn == curRn && (maskedType < 0 || prevCt == curCt)) {
        out[i] = prevHit;
        continue;
      }
      bool hit = false;
      for (auto* s : sets) if (s->count(curRn)) { hit = true; break; }
      if (!hit) for (auto* e : extra) if (curRn == *e) { hit = true; break; }
      if (!hit && maskedType >= 0) hit = (curRn == Q_MASKED && curCt == maskedType);
      prevRn = &curRn;
      prevCt = curCt;
      prevHit = hit ? 1 : 0;
      out[i] = prevHit;
    }
    return FastVal::boolArr(std::move(out));
  };
  auto backboneSet = [&](const std::unordered_set<int>& polyTypes, const std::unordered_set<string>& bb, bool inside) {
    vector<uint8_t> out(n);
    uint64_t mask = 0;
    const bool fastMask = makeTypeMask(polyTypes, mask);
    vector<std::string_view> bbList;
    if (bb.size() <= 16) {
      bbList.reserve(bb.size());
      for (const string& s : bb) bbList.emplace_back(s);
    }
    const bool fastBb = !bbList.empty();
    for (size_t i = 0; i < n; ++i) {
      const bool isPoly = fastMask ? ((unsigned)ct[i] < 64u && ((mask >> (unsigned)ct[i]) & 1ULL))
                                   : (polyTypes.count(ct[i]) > 0);
      if (!isPoly) { out[i] = 0; continue; }
      bool inBb = false;
      if (fastBb) {
        const std::string_view cur = an[i];
        for (const std::string_view b : bbList) if (cur == b) { inBb = true; break; }
      } else {
        inBb = bb.count(an[i]) > 0;
      }
      out[i] = (inBb == inside) ? 1 : 0;
    }
    return FastVal::boolArr(std::move(out));
  };
  auto backboneEq = [&](int polyType, const std::unordered_set<string>& bb, bool inside) {
    vector<uint8_t> out(n);
    vector<std::string_view> bbList;
    if (bb.size() <= 16) {
      bbList.reserve(bb.size());
      for (const string& s : bb) bbList.emplace_back(s);
    }
    const bool fastBb = !bbList.empty();
    for (size_t i = 0; i < n; ++i) {
      if (ct[i] != polyType) { out[i] = 0; continue; }
      bool inBb = false;
      if (fastBb) {
        const std::string_view cur = an[i];
        for (const std::string_view b : bbList) if (cur == b) { inBb = true; break; }
      } else {
        inBb = bb.count(an[i]) > 0;
      }
      out[i] = (inBb == inside) ? 1 : 0;
    }
    return FastVal::boolArr(std::move(out));
  };
  auto startsMask = [&](const vector<int>& starts) {
    vector<uint8_t> out(n, 0);
    for (const int s : starts) out[(size_t)s] = 1;
    return FastVal::boolArr(std::move(out));
  };
  if (name == "is_protein") return typeIn(Q_PROTEIN_CHAIN_TYPES);
  if (name == "is_nucleic_acid") return typeIn(Q_NUCLEIC_CHAIN_TYPES);
  if (name == "is_dna") return typeEq(Q_CHAIN_DNA);
  if (name == "is_rna") return typeEq(Q_CHAIN_RNA);
  if (name == "is_polymer") return typeIn(Q_POLYMER_CHAIN_TYPES);
  if (name == "is_ligand") return typeIn(Q_NON_POLYMER_CHAIN_TYPES);
  if (name == "is_standard_aa") return named({&Q_STANDARD_AA}, {}, -1);
  if (name == "is_standard_or_unknown_aa") return named({&Q_STANDARD_AA}, {&Q_UNKNOWN_AA}, -1);
  if (name == "is_standard_unknown_or_masked_aa") return named({&Q_STANDARD_AA}, {&Q_UNKNOWN_AA}, Q_CHAIN_POLYPEPTIDE_L);
  if (name == "is_standard_rna") return named({&Q_STANDARD_RNA}, {}, -1);
  if (name == "is_standard_dna") return named({&Q_STANDARD_DNA}, {}, -1);
  if (name == "is_standard_or_unknown_rna") return named({&Q_STANDARD_RNA}, {&Q_UNKNOWN_RNA}, -1);
  if (name == "is_standard_or_unknown_dna") return named({&Q_STANDARD_DNA}, {&Q_UNKNOWN_DNA}, -1);
  if (name == "is_standard_unknown_or_masked_rna") return named({&Q_STANDARD_RNA}, {&Q_UNKNOWN_RNA}, Q_CHAIN_RNA);
  if (name == "is_standard_unknown_or_masked_dna") return named({&Q_STANDARD_DNA}, {&Q_UNKNOWN_DNA}, Q_CHAIN_DNA);
  if (name == "is_protein_backbone") return backboneSet(Q_PROTEIN_CHAIN_TYPES, Q_PROTEIN_BACKBONE_ATOM_NAMES, true);
  if (name == "is_protein_sidechain") return backboneSet(Q_PROTEIN_CHAIN_TYPES, Q_PROTEIN_BACKBONE_ATOM_NAMES, false);
  if (name == "is_rna_backbone") return backboneEq(Q_CHAIN_RNA, Q_RNA_BACKBONE_ATOM_NAMES, true);
  if (name == "is_dna_backbone") return backboneEq(Q_CHAIN_DNA, Q_DNA_BACKBONE_ATOM_NAMES, true);
  if (name == "is_nucleic_acid_backbone") return backboneSet(Q_NUCLEIC_CHAIN_TYPES, Q_NUCLEIC_ACID_BACKBONE_ATOM_NAMES, true);
  if (name == "is_pyrimidine") return named({&Q_PYRIMIDINE_RESIDUES}, {}, -1);
  if (name == "is_purine") return named({&Q_PURINE_RESIDUES}, {}, -1);
  if (name == "is_metal") return FastVal::boolArr(vector<uint8_t>(n, 0));
  if (name == "is_carbohydrate") return named({&Q_CARBOHYDRATE_NAMES}, {}, -1);
  if (name == "is_tip_atom") {
    vector<uint8_t> out(n);
    const string* prevRn = nullptr;
    const std::unordered_set<string>* prevSet = nullptr;
    for (size_t i = 0; i < n; ++i) {
      const string& curRn = rn[i];
      if (!prevRn || *prevRn != curRn) {
        prevRn = &curRn;
        auto it = Q_TIP_ATOM_NAMES.find(curRn);
        prevSet = (it == Q_TIP_ATOM_NAMES.end()) ? nullptr : &it->second;
      }
      out[i] = (prevSet && prevSet->count(an[i])) ? 1 : 0;
    }
    return FastVal::boolArr(std::move(out));
  }
  if (name == "is_res_start") return startsMask(residueStarts(a));
  if (name == "is_chain_start") return startsMask(chainStarts(a));
  if (name == "is_token_start") return startsMask(tokenStartsNoStop(a));
  if (name == "token_id") {
    const vector<int> starts = tokenStartsNoStop(a);
    vector<int> out(n);
    for (size_t t = 0; t < starts.size(); ++t) {
      const size_t b = t + 1 < starts.size() ? (size_t)starts[t + 1] : n;
      for (size_t i = (size_t)starts[t]; i < b; ++i) out[i] = (int)t;
    }
    return FastVal::intArr(std::move(out));
  }
  if (name == "res_min_occupancy") return FastVal::dblArr(spreadMinDouble(residueStarts(a), n, a.site.occupancy));
  if (name == "token_min_occupancy") return FastVal::dblArr(spreadMinDouble(tokenStartsNoStop(a), n, a.site.occupancy));
  if (name == "res_has_tip_atom") {
    const vector<int> starts = residueStarts(a);
    vector<uint8_t> out(n, 0);
    const string* prevRn = nullptr;
    const std::unordered_set<string>* prevSet = nullptr;
    for (size_t s = 0; s < starts.size(); ++s) {
      const size_t lo = (size_t)starts[s], hi = s + 1 < starts.size() ? (size_t)starts[s + 1] : n;
      bool any = false;
      for (size_t i = lo; i < hi; ++i) {
        const string& curRn = rn[i];
        if (!prevRn || *prevRn != curRn) {
          prevRn = &curRn;
          auto it = Q_TIP_ATOM_NAMES.find(curRn);
          prevSet = (it == Q_TIP_ATOM_NAMES.end()) ? nullptr : &it->second;
        }
        if (prevSet && prevSet->count(an[i])) { any = true; break; }
      }
      if (any) std::memset(out.data() + lo, 1, hi - lo);
    }
    return FastVal::boolArr(std::move(out));
  }
  if (name == "within_chain_res_idx") {
    const vector<string>& group = a.ids.chainIid.size() == n ? a.ids.chainIid : a.site.chainId;
    vector<int> out(n);
    std::unordered_map<string, int> seen;
    const vector<int> starts = residueStarts(a);
    for (size_t s = 0; s < starts.size(); ++s) {
      const size_t b = s + 1 < starts.size() ? (size_t)starts[s + 1] : n;
      const int k = seen[group[(size_t)starts[s]]]++;
      for (size_t i = (size_t)starts[s]; i < b; ++i) out[i] = k;
    }
    return FastVal::intArr(std::move(out));
  }
  return std::nullopt;
}

inline std::optional<FastVal> attributeFast(const atoms::AtomArray& a, const string& name) {
  const size_t n = a.n();
  const cif::AtomSite& s = a.site;
  if (name == "x") return FastVal::dblRef(&s.x);
  if (name == "y") return FastVal::dblRef(&s.y);
  if (name == "z") return FastVal::dblRef(&s.z);
  if (name == "b_factor") return s.noBFactorColumn ? std::nullopt : std::optional<FastVal>(FastVal::dblRef(&s.bFactor));
  if (name == "altloc_id" || name == "label_alt_id") return FastVal::strRef(&s.labelAltId);
  if (name == "transformation_id") return FastVal::strConst("1", n);
  static const std::unordered_map<string, vector<string> cif::AtomSite::*> STR = {
      {"element", &cif::AtomSite::element}, {"atom_name", &cif::AtomSite::atomName},
      {"res_name", &cif::AtomSite::resName}, {"chain_id", &cif::AtomSite::chainId},
      {"ins_code", &cif::AtomSite::insCode}, {"chem_comp_type", &cif::AtomSite::chemCompType}};
  static const std::unordered_map<string, vector<int> cif::AtomSite::*> INT = {
      {"label_entity_id", &cif::AtomSite::labelEntityId}, {"res_id", &cif::AtomSite::resId},
      {"auth_seq_id", &cif::AtomSite::authSeqId}, {"charge", &cif::AtomSite::charge},
      {"chain_type", &cif::AtomSite::chainType}, {"atomic_number", &cif::AtomSite::atomicNumber}};
  if (auto it = STR.find(name); it != STR.end() && (s.*(it->second)).size() == n) return FastVal::strRef(&(s.*(it->second)));
  if (auto it = INT.find(name); it != INT.end() && (s.*(it->second)).size() == n) return FastVal::intRef(&(s.*(it->second)));
  if (name == "occupancy") return FastVal::dblRef(&s.occupancy);
  if (name == "hetero") return FastVal::boolRef(&s.hetero);
  if (name == "is_polymer" && s.isPolymer.size() == n) return FastVal::boolRef(&s.isPolymer);
  if (name == "atom_id") return a.atomId.size() == n ? FastVal::intRef(&a.atomId) : FastVal::intRef(&s.atomId);
  static const std::unordered_map<string, vector<string> cif::Ids::*> ISTR = {
      {"pn_unit_id", &cif::Ids::pnUnitId}, {"chain_iid", &cif::Ids::chainIid},
      {"pn_unit_iid", &cif::Ids::pnUnitIid}};
  static const std::unordered_map<string, vector<int> cif::Ids::*> IINT = {
      {"molecule_id", &cif::Ids::moleculeId}, {"chain_entity", &cif::Ids::chainEntity},
      {"pn_unit_entity", &cif::Ids::pnUnitEntity}, {"molecule_entity", &cif::Ids::moleculeEntity},
      {"molecule_iid", &cif::Ids::moleculeIid}};
  if (auto it = ISTR.find(name); it != ISTR.end() && (a.ids.*(it->second)).size() == n) return FastVal::strRef(&(a.ids.*(it->second)));
  if (auto it = IINT.find(name); it != IINT.end() && (a.ids.*(it->second)).size() == n) return FastVal::intRef(&(a.ids.*(it->second)));
  static const std::unordered_map<string, vector<uint8_t> atoms::AtomArray::*> FLAGS = {
      {"is_protein", &atoms::AtomArray::isProtein}, {"is_rna", &atoms::AtomArray::isRna},
      {"is_dna", &atoms::AtomArray::isDna}, {"is_nucleic_acid", &atoms::AtomArray::isNucleicAcid},
      {"is_protein_backbone", &atoms::AtomArray::isProteinBackbone},
      {"is_rna_backbone", &atoms::AtomArray::isRnaBackbone},
      {"is_dna_backbone", &atoms::AtomArray::isDnaBackbone},
      {"is_nucleic_acid_backbone", &atoms::AtomArray::isNucleicAcidBackbone},
      {"is_standard_aa", &atoms::AtomArray::isStandardAa},
      {"is_standard_or_unknown_aa", &atoms::AtomArray::isStandardOrUnknownAa},
      {"is_standard_unknown_or_masked_aa", &atoms::AtomArray::isStandardUnknownOrMaskedAa},
      {"is_standard_rna", &atoms::AtomArray::isStandardRna},
      {"is_standard_or_unknown_rna", &atoms::AtomArray::isStandardOrUnknownRna},
      {"is_standard_unknown_or_masked_rna", &atoms::AtomArray::isStandardUnknownOrMaskedRna},
      {"is_standard_dna", &atoms::AtomArray::isStandardDna},
      {"is_standard_or_unknown_dna", &atoms::AtomArray::isStandardOrUnknownDna},
      {"is_standard_unknown_or_masked_dna", &atoms::AtomArray::isStandardUnknownOrMaskedDna},
      {"atomize", &atoms::AtomArray::atomize},
      {"is_covalent_modification", &atoms::AtomArray::isCovalentModification},
      {"is_unindexed_source", &atoms::AtomArray::isUnindexedSource},
      {"supports_local_latent", &atoms::AtomArray::supportsLocalLatent}};
  static const std::unordered_map<string, vector<int> atoms::AtomArray::*> STAGE = {
      {"token_id", &atoms::AtomArray::tokenId},
      {"within_chain_source_res_idx", &atoms::AtomArray::withinChainSourceResIdx},
      {"insertion_source_idx", &atoms::AtomArray::insertionSourceIdx}};
  if (auto it = FLAGS.find(name); it != FLAGS.end() && (a.*(it->second)).size() == n && n) return FastVal::boolRef(&(a.*(it->second)));
  if (auto it = STAGE.find(name); it != STAGE.end() && (a.*(it->second)).size() == n && n) return FastVal::intRef(&(a.*(it->second)));
  if (auto it = a.ann.ints.find(name); it != a.ann.ints.end() && it->second.size() == n) return FastVal::intRef(&it->second);
  if (auto it = a.ann.strings.find(name); it != a.ann.strings.end() && it->second.size() == n) return FastVal::strRef(&it->second);
  if (auto it = a.ann.floats.find(name); it != a.ann.floats.end()) {
    if (it->second.size() == n) return FastVal::dblRef(&it->second);
    if (n && it->second.size() == n * 3) return FastVal::qVec(vector<Q>(n, Q::obj()));
  }
  return derivedFast(a, name);
}

enum CmpOp { EQ, NE, LT, LE, GT, GE };

inline CmpOp parseCmpOp(const string& op) {
  if (op == "==") return EQ;
  if (op == "!=") return NE;
  if (op == "<") return LT;
  if (op == "<=") return LE;
  if (op == ">") return GT;
  return GE;
}

template <class T>
inline bool applyCmpScalar(CmpOp op, const T& x, const T& y) {
  switch (op) {
    case EQ: return x == y;
    case NE: return x != y;
    case LT: return x < y;
    case LE: return x <= y;
    case GT: return x > y;
    case GE: return x >= y;
  }
  return false;
}

inline CmpOp flipCmpOp(CmpOp op) {
  switch (op) {
    case EQ: return EQ;
    case NE: return NE;
    case LT: return GT;
    case LE: return GE;
    case GT: return LT;
    case GE: return LE;
  }
  return EQ;
}

inline FastVal cmpArrScalar(const string& opStr, CmpOp op, const FastVal& arr, const Q& sc, bool flipped) {
  const size_t len = arr.arrLen();
  if (arr.isNumArr()) {
    if (sc.t != Q::NUM) {
      if (op == EQ) return FastVal::boolArr(vector<uint8_t>(len, 0));
      if (op == NE) return FastVal::boolArr(vector<uint8_t>(len, 1));
      if (len > 0) throw Error("'" + opStr + "' not supported between these operand types");
      return FastVal::boolArr({});
    }
    const double rhs = sc.d;
    vector<uint8_t> out(len);
    if (arr.k == FastVal::INT_REF || arr.k == FastVal::INT_ARR) {
      const auto& v = arr.k == FastVal::INT_REF ? *arr.iRef : arr.iArr;
      for (size_t i = 0; i < len; ++i) out[i] = applyCmpScalar(op, (double)v[i], rhs) ? 1 : 0;
    } else if (arr.k == FastVal::DBL_REF || arr.k == FastVal::DBL_ARR) {
      const auto& v = arr.k == FastVal::DBL_REF ? *arr.dRef : arr.dArr;
      for (size_t i = 0; i < len; ++i) out[i] = applyCmpScalar(op, v[i], rhs) ? 1 : 0;
    } else {
      const auto& v = arr.k == FastVal::BOOL_REF ? *arr.bRef : arr.bArr;
      for (size_t i = 0; i < len; ++i) out[i] = applyCmpScalar(op, (double)v[i], rhs) ? 1 : 0;
    }
    return FastVal::boolArr(std::move(out));
  }
  if (arr.isStrArr()) {
    if (sc.t != Q::STR) {
      if (op == EQ) return FastVal::boolArr(vector<uint8_t>(len, 0));
      if (op == NE) return FastVal::boolArr(vector<uint8_t>(len, 1));
      if (len > 0) throw Error("'" + opStr + "' not supported between these operand types");
      return FastVal::boolArr({});
    }
    if (arr.k == FastVal::STR_CONST) {
      return FastVal::boolArr(vector<uint8_t>(len, applyCmpScalar(op, arr.sConst, sc.s) ? 1 : 0));
    }
    const auto& v = *arr.sRef;
    vector<uint8_t> out(len);
    for (size_t i = 0; i < len; ++i) out[i] = applyCmpScalar(op, v[i], sc.s) ? 1 : 0;
    return FastVal::boolArr(std::move(out));
  }
  // Q_ARR fallback: preserve operand order when called from SC <op> ARR.
  vector<uint8_t> out(len);
  if (flipped) {
    for (size_t i = 0; i < len; ++i) out[i] = cmp(opStr, sc, arr.qArr[i]) ? 1 : 0;
  } else {
    for (size_t i = 0; i < len; ++i) out[i] = cmp(opStr, arr.qArr[i], sc) ? 1 : 0;
  }
  return FastVal::boolArr(std::move(out));
}

inline FastVal cmpFast(const string& opStr, const FastVal& left, const FastVal& right) {
  const CmpOp op = parseCmpOp(opStr);
  if (left.k == FastVal::SC && right.k == FastVal::SC) return FastVal::scalar(qb(cmp(opStr, left.sc, right.sc)));
  if (left.isArr() && right.k == FastVal::SC) return cmpArrScalar(opStr, op, left, right.sc, false);
  if (left.k == FastVal::SC && right.isArr()) return cmpArrScalar(opStr, flipCmpOp(op), right, left.sc, true);
  if (left.isArr() && right.isArr()) {
    const size_t len = left.arrLen();
    if (len != right.arrLen()) throw Error("operands could not be broadcast together");
    if (left.isNumArr() && right.isNumArr()) {
      vector<uint8_t> out(len);
      for (size_t i = 0; i < len; ++i) out[i] = applyCmpScalar(op, left.numAt(i), right.numAt(i)) ? 1 : 0;
      return FastVal::boolArr(std::move(out));
    }
    if (left.isStrArr() && right.isStrArr()) {
      vector<uint8_t> out(len);
      for (size_t i = 0; i < len; ++i) {
        const string& a = left.k == FastVal::STR_CONST ? left.sConst : (*left.sRef)[i];
        const string& b = right.k == FastVal::STR_CONST ? right.sConst : (*right.sRef)[i];
        out[i] = applyCmpScalar(op, a, b) ? 1 : 0;
      }
      return FastVal::boolArr(std::move(out));
    }
    if ((left.isNumArr() && right.isStrArr()) || (left.isStrArr() && right.isNumArr())) {
      if (op == EQ) return FastVal::boolArr(vector<uint8_t>(len, 0));
      if (op == NE) return FastVal::boolArr(vector<uint8_t>(len, 1));
      if (len > 0) throw Error("'" + opStr + "' not supported between these operand types");
      return FastVal::boolArr({});
    }
  }
  // Fallback for LIST / Q_ARR combinations
  const Val r = elementwise(toPublicVal(left), toPublicVal(right), [&](const Q& x, const Q& y) { return qb(cmp(opStr, x, y)); });
  if (r.k == Val::SC) return FastVal::scalar(r.sc);
  vector<uint8_t> out(r.arr.size());
  for (size_t i = 0; i < r.arr.size(); ++i) out[i] = truthy(r.arr[i]) ? 1 : 0;
  return FastVal::boolArr(std::move(out));
}

inline FastVal inFast(bool invert, const FastVal& left, const FastVal& right) {
  if (right.k == FastVal::SC) throw Error("Argument is not iterable");
  vector<Q> pool = toQVec(right);
  if (!left.isArr()) {
    const Q& key = left.k == FastVal::SC ? left.sc : Q::obj();
    bool hit = false;
    for (const Q& y : pool) if (cmp("==", key, y)) { hit = true; break; }
    return FastVal::scalar(qb(hit != invert));
  }
  const size_t len = left.arrLen();
  bool anyStr = false;
  for (const Q& y : pool) if (y.t == Q::STR) { anyStr = true; break; }
  if (anyStr) {
    if (left.isNumArr()) return FastVal::boolArr(vector<uint8_t>(len, invert ? 1 : 0));
    vector<string> sPool;
    sPool.reserve(pool.size());
    for (const Q& y : pool) sPool.push_back(jsString(y));
    if (left.isStrArr()) {
      vector<uint8_t> out(len);
      if (sPool.size() > 16) {
        std::unordered_set<string> set(sPool.begin(), sPool.end());
        if (left.k == FastVal::STR_CONST) {
          return FastVal::boolArr(vector<uint8_t>(len, (set.count(left.sConst) > 0) != invert ? 1 : 0));
        }
        const auto& v = *left.sRef;
        for (size_t i = 0; i < len; ++i) out[i] = ((set.count(v[i]) > 0) != invert) ? 1 : 0;
      } else {
        if (left.k == FastVal::STR_CONST) {
          bool hit = std::find(sPool.begin(), sPool.end(), left.sConst) != sPool.end();
          return FastVal::boolArr(vector<uint8_t>(len, (hit != invert) ? 1 : 0));
        }
        const auto& v = *left.sRef;
        for (size_t i = 0; i < len; ++i) {
          bool hit = false;
          for (const string& s : sPool) if (v[i] == s) { hit = true; break; }
          out[i] = (hit != invert) ? 1 : 0;
        }
      }
      return FastVal::boolArr(std::move(out));
    }
    // Q_ARR with coerced string pool
    for (size_t i = 0; i < pool.size(); ++i) pool[i] = Q::str(std::move(sPool[i]));
    vector<uint8_t> out(len);
    for (size_t i = 0; i < len; ++i) {
      bool hit = false;
      for (const Q& y : pool) if (cmp("==", left.qArr[i], y)) { hit = true; break; }
      out[i] = (hit != invert) ? 1 : 0;
    }
    return FastVal::boolArr(std::move(out));
  }
  // No strings in pool
  if (left.isStrArr()) return FastVal::boolArr(vector<uint8_t>(len, invert ? 1 : 0));
  if (left.isNumArr()) {
    vector<double> dPool;
    dPool.reserve(pool.size());
    for (const Q& y : pool) {
      if (y.t == Q::NUM && !std::isnan(y.d)) dPool.push_back(y.d == 0.0 ? 0.0 : y.d);
    }
    vector<uint8_t> out(len);
    if (dPool.size() > 16) {
      std::unordered_set<double> set(dPool.begin(), dPool.end());
      for (size_t i = 0; i < len; ++i) {
        const double x = left.numAt(i);
        const bool hit = !std::isnan(x) && set.count(x == 0.0 ? 0.0 : x) > 0;
        out[i] = (hit != invert) ? 1 : 0;
      }
    } else {
      for (size_t i = 0; i < len; ++i) {
        const double x = left.numAt(i);
        bool hit = false;
        for (const double y : dPool) if (x == y) { hit = true; break; }
        out[i] = (hit != invert) ? 1 : 0;
      }
    }
    return FastVal::boolArr(std::move(out));
  }
  vector<uint8_t> out(len);
  for (size_t i = 0; i < len; ++i) {
    bool hit = false;
    for (const Q& y : pool) if (cmp("==", left.qArr[i], y)) { hit = true; break; }
    out[i] = (hit != invert) ? 1 : 0;
  }
  return FastVal::boolArr(std::move(out));
}

inline FastVal spreadNumericSegments(const vector<int>& starts, size_t n, const FastVal& data, const string& red) {
  auto runTyped = [&](const auto& v) -> FastVal {
    validateSegmentStarts(starts, n, v.size(), "spreadNumericSegments");
    if (red == "all" || red == "any") {
      const bool isAll = red == "all";
      vector<uint8_t> out(n);
      for (size_t s = 0; s < starts.size(); ++s) {
        const size_t lo = (size_t)starts[s], hi = s + 1 < starts.size() ? (size_t)starts[s + 1] : n;
        if (lo == hi) continue;
        bool r = isAll;
        for (size_t i = lo; i < hi; ++i) {
          const bool t = v[i] != 0;
          if (isAll ? !t : t) { r = !isAll; break; }
        }
        const uint8_t b = r ? 1 : 0;
        for (size_t i = lo; i < hi; ++i) out[i] = b;
      }
      return FastVal::boolArr(std::move(out));
    }
    vector<double> out(n);
    for (size_t s = 0; s < starts.size(); ++s) {
      const size_t lo = (size_t)starts[s], hi = s + 1 < starts.size() ? (size_t)starts[s + 1] : n;
      if (lo == hi) continue;
      double r = 0.0;
      if (red == "min") {
        r = INFINITY;
        for (size_t i = lo; i < hi; ++i) {
          const double x = (double)v[i];
          if (std::isnan(x)) { r = NAN; break; }
          if (x < r) r = x;
        }
      } else if (red == "max") {
        r = -INFINITY;
        for (size_t i = lo; i < hi; ++i) {
          const double x = (double)v[i];
          if (std::isnan(x)) { r = NAN; break; }
          if (x > r) r = x;
        }
      } else {
        double acc = 0.0;
        for (size_t i = lo; i < hi; ++i) acc += (double)v[i];
        r = (red == "mean") ? (acc / (double)(hi - lo)) : acc;
      }
      for (size_t i = lo; i < hi; ++i) out[i] = r;
    }
    return FastVal::dblArr(std::move(out));
  };
  switch (data.k) {
    case FastVal::BOOL_ARR: return runTyped(data.bArr);
    case FastVal::BOOL_REF:
      if (!data.bRef) throw std::out_of_range("spreadNumericSegments: null bool reference");
      return runTyped(*data.bRef);
    case FastVal::INT_ARR: return runTyped(data.iArr);
    case FastVal::INT_REF:
      if (!data.iRef) throw std::out_of_range("spreadNumericSegments: null int reference");
      return runTyped(*data.iRef);
    case FastVal::DBL_ARR: return runTyped(data.dArr);
    case FastVal::DBL_REF:
      if (!data.dRef) throw std::out_of_range("spreadNumericSegments: null double reference");
      return runTyped(*data.dRef);
    default: return FastVal::dblArr({});
  }
}

inline FastVal spreadNumericGroups(const vector<vector<size_t>>& groups, size_t n, const FastVal& data, const string& red) {
  size_t dataSize = 0;
  switch (data.k) {
    case FastVal::BOOL_ARR: dataSize = data.bArr.size(); break;
    case FastVal::INT_ARR: dataSize = data.iArr.size(); break;
    case FastVal::DBL_ARR: dataSize = data.dArr.size(); break;
    case FastVal::BOOL_REF:
      if (!data.bRef) throw std::out_of_range("spreadNumericGroups: null bool reference");
      dataSize = data.bRef->size();
      break;
    case FastVal::INT_REF:
      if (!data.iRef) throw std::out_of_range("spreadNumericGroups: null int reference");
      dataSize = data.iRef->size();
      break;
    case FastVal::DBL_REF:
      if (!data.dRef) throw std::out_of_range("spreadNumericGroups: null double reference");
      dataSize = data.dRef->size();
      break;
    default: dataSize = 0; break;
  }
  if (n > dataSize) throw std::out_of_range("spreadNumericGroups: n exceeds data size");
  for (const auto& idx : groups) {
    for (const size_t i : idx) {
      if (i >= n || i >= dataSize)
        throw std::out_of_range("spreadNumericGroups: group index out of range");
    }
  }
  if (red == "all" || red == "any") {
    const bool isAll = red == "all";
    vector<uint8_t> out(n);
    for (const auto& idx : groups) {
      if (idx.empty()) continue;
      bool r = isAll;
      for (const size_t i : idx) {
        const bool t = data.numAt(i) != 0.0;
        if (isAll ? !t : t) { r = !isAll; break; }
      }
      const uint8_t v = r ? 1 : 0;
      for (const size_t i : idx) out[i] = v;
    }
    return FastVal::boolArr(std::move(out));
  }
  vector<double> out(n);
  for (const auto& idx : groups) {
    if (idx.empty()) continue;
    double r = 0.0;
    if (red == "min") {
      r = INFINITY;
      for (const size_t i : idx) {
        const double x = data.numAt(i);
        if (std::isnan(x)) { r = NAN; break; }
        if (x < r) r = x;
      }
    } else if (red == "max") {
      r = -INFINITY;
      for (const size_t i : idx) {
        const double x = data.numAt(i);
        if (std::isnan(x)) { r = NAN; break; }
        if (x > r) r = x;
      }
    } else {
      double acc = 0.0;
      for (const size_t i : idx) acc += data.numAt(i);
      r = (red == "mean") ? (acc / (double)idx.size()) : acc;
    }
    for (const size_t i : idx) out[i] = r;
  }
  return FastVal::dblArr(std::move(out));
}

inline FastVal evaluateFast(const Node& node, const atoms::AtomArray& a, int depth = 0) {
  if (depth > MAX_QUERY_DEPTH) throw Error("selection query exceeds maximum evaluation depth");
  const size_t n = a.n();
  auto ev = [&](const Node& x) { return evaluateFast(x, a, depth + 1); };
  switch (node.k) {
    case Node::CONST: return FastVal::scalar(node.v);
    case Node::LIST:
    case Node::TUPLE: {
      FastVal v;
      v.k = FastVal::LIST;
      v.list.reserve(node.kids.size());
      for (const Node& e : node.kids) v.list.push_back(ev(e));
      return v;
    }
    case Node::NAME: {
      auto v = attributeFast(a, node.id);
      if (!v) throw Error("Name '" + node.id + "' is not defined");
      return std::move(*v);
    }
    case Node::COMPARE: {
      FastVal left = ev(node.kids[0]);
      std::optional<FastVal> result;
      for (size_t j = 0; j < node.ops.size(); ++j) {
        const string& op = node.ops[j];
        FastVal right = ev(node.kids[j + 1]);
        FastVal r;
        if (op == "in" || op == "not in") {
          r = inFast(op == "not in", left, right);
        } else if (op == "is" || op == "is not") {
          throw Error("Unsupported comparison operator: " + op);
        } else {
          r = cmpFast(op, left, right);
        }
        if (!result) {
          result = std::move(r);
        } else if (result->k == FastVal::SC && r.k == FastVal::SC) {
          result = FastVal::scalar(qb(truthy(result->sc) && truthy(r.sc)));
        } else {
          if (result->isArr() && r.isArr() && result->arrLen() != r.arrLen()) {
            throw Error("operands could not be broadcast together");
          }
          const size_t len = result->isArr() ? result->arrLen() : (r.isArr() ? r.arrLen() : n);
          vector<uint8_t> lhs = ensureBoolFast(*result, len);
          const vector<uint8_t> rhs = ensureBoolFast(r, len);
          for (size_t i = 0; i < len; ++i) lhs[i] = (lhs[i] && rhs[i]) ? 1 : 0;
          result = FastVal::boolArr(std::move(lhs));
        }
        left = std::move(right);
      }
      return std::move(*result);
    }
    case Node::BOOL: {
      const bool isAnd = node.op == "and";
      vector<uint8_t> acc = ensureBoolMove(ev(node.kids[0]), n);
      for (size_t k = 1; k < node.kids.size(); ++k) {
        const FastVal rv = ev(node.kids[k]);
        if (rv.k == FastVal::BOOL_ARR && rv.bArr.size() == n) {
          if (isAnd) { for (size_t i = 0; i < n; ++i) acc[i] &= rv.bArr[i]; }
          else       { for (size_t i = 0; i < n; ++i) acc[i] |= rv.bArr[i]; }
        } else {
          const vector<uint8_t> v = ensureBoolFast(rv, n);
          if (isAnd) { for (size_t i = 0; i < n; ++i) acc[i] &= v[i]; }
          else       { for (size_t i = 0; i < n; ++i) acc[i] |= v[i]; }
        }
      }
      return FastVal::boolArr(std::move(acc));
    }
    case Node::BINOP: {
      if (node.op != "&" && node.op != "|") throw Error("Unsupported binary operation: " + node.op);
      const bool isAnd = node.op == "&";
      vector<uint8_t> acc = ensureBoolMove(ev(node.kids[0]), n);
      for (size_t k = 1; k < node.kids.size(); ++k) {
        const FastVal rv = ev(node.kids[k]);
        if (rv.k == FastVal::BOOL_ARR && rv.bArr.size() == n) {
          if (isAnd) { for (size_t i = 0; i < n; ++i) acc[i] &= rv.bArr[i]; }
          else       { for (size_t i = 0; i < n; ++i) acc[i] |= rv.bArr[i]; }
        } else {
          const vector<uint8_t> rhs = ensureBoolFast(rv, n);
          if (isAnd) { for (size_t i = 0; i < n; ++i) acc[i] &= rhs[i]; }
          else       { for (size_t i = 0; i < n; ++i) acc[i] |= rhs[i]; }
        }
      }
      return FastVal::boolArr(std::move(acc));
    }
    case Node::UNARY: {
      FastVal v = ev(node.kids[0]);
      if (node.op == "not" || node.op == "~") {
        vector<uint8_t> b = ensureBoolMove(std::move(v), n);
        for (auto& x : b) x ^= 1u;
        return FastVal::boolArr(std::move(b));
      }
      auto check = [&](const Q& x) {
        if (x.t == Q::STR) throw Error("bad operand type for unary " + node.op + ": 'str'");
        if (node.op == "+") return x;
        return Q::num(-toNumber(x));
      };
      if (v.k == FastVal::SC) return FastVal::scalar(check(v.sc));
      if (v.isNumArr()) {
        const size_t len = v.arrLen();
        if (node.op == "+") {
          vector<double> out(len);
          for (size_t i = 0; i < len; ++i) out[i] = v.numAt(i);
          return FastVal::dblArr(std::move(out));
        }
        vector<double> out(len);
        for (size_t i = 0; i < len; ++i) out[i] = -v.numAt(i);
        return FastVal::dblArr(std::move(out));
      }
      vector<Q> out = toQVec(v);
      for (Q& x : out) x = check(x);
      return FastVal::qVec(std::move(out));
    }
    case Node::CALL: {
      const Node& func = node.kids[0];
      const size_t nArgs = node.kids.size() - 1;
      if (func.k != Node::NAME) throw Error("Complex function calls not supported");
      const string& fn = func.id;
      if (fn != "apply_and_spread" && fn != "has_nan_coord" && fn != "has_bonds" && fn != "sa_mask" &&
          fn != "sel") {
        throw Error("Function '" + fn + "' is not defined");
      }
      if (fn == "apply_and_spread") {
        if (nArgs != 3 || node.keywords) {
          throw Error("Function 'apply_and_spread' expects level, data, and reduction arguments");
        }
        const FastVal level = ev(node.kids[1]), data = ev(node.kids[2]), red = ev(node.kids[3]);
        if (level.k != FastVal::SC || level.sc.t != Q::STR) throw Error("apply_and_spread() level must be a string");
        if (red.k != FastVal::SC || red.sc.t != Q::STR) throw Error("apply_and_spread() reduction must be a string");
        const Reduction* reduce = reduction(red.sc.s);
        if (!reduce) throw Error("Unknown apply_and_spread() reduction '" + red.sc.s + "'");
        const size_t dataLen = data.k == FastVal::LIST ? data.list.size() : (data.isArr() ? data.arrLen() : 0);
        if (data.k == FastVal::SC || dataLen != n) {
          throw Error("apply_and_spread() data must have one value per atom");
        }
        const string& lv = level.sc.s;
        if (lv == "atom") throw Error("Apply and spread does not make sense for atom level.");
        if (lv == "residue") {
          const vector<int> starts = residueStarts(a);
          if (data.isNumArr()) return spreadNumericSegments(starts, n, data, red.sc.s);
          return FastVal::qVec(spreadSegments(starts, n, toQVec(data), *reduce));
        }
        if (lv == "token") {
          const vector<int> starts = tokenStartsNoStop(a);
          if (data.isNumArr()) return spreadNumericSegments(starts, n, data, red.sc.s);
          return FastVal::qVec(spreadSegments(starts, n, toQVec(data), *reduce));
        }
        if (lv == "chain" || lv == "molecule" || lv == "system") {
          if (lv == "system") {
            if (n == 0) return FastVal::qVec({});
            if (data.isNumArr()) {
              vector<int> s0 = {0};
              return spreadNumericSegments(s0, n, data, red.sc.s);
            }
            const vector<Q> values = toQVec(data);
            return FastVal::qVec(vector<Q>(n, (*reduce)(values)));
          }
          vector<vector<size_t>> groups;
          if (lv == "chain") {
            const vector<string>& key = a.ids.chainIid.size() == n ? a.ids.chainIid : a.site.chainId;
            if (key.size() != n) throw Error("no chain_id annotation");
            std::unordered_map<string, size_t> gMap;
            for (size_t i = 0; i < n; ++i) {
              auto [it, ins] = gMap.emplace(key[i], groups.size());
              if (ins) groups.emplace_back();
              groups[it->second].push_back(i);
            }
          } else {
            if (a.ids.moleculeId.size() != n) throw Error("no molecule_id annotation");
            std::unordered_map<int, size_t> gMap;
            for (size_t i = 0; i < n; ++i) {
              auto [it, ins] = gMap.emplace(a.ids.moleculeId[i], groups.size());
              if (ins) groups.emplace_back();
              groups[it->second].push_back(i);
            }
          }
          if (data.isNumArr()) return spreadNumericGroups(groups, n, data, red.sc.s);
          const vector<Q> values = toQVec(data);
          vector<Q> spread(n);
          for (const auto& idx : groups) {
            vector<Q> xs;
            xs.reserve(idx.size());
            for (const size_t i : idx) xs.push_back(values[i]);
            const Q r = (*reduce)(xs);
            for (const size_t i : idx) spread[i] = r;
          }
          return FastVal::qVec(std::move(spread));
        }
        throw Error("'" + lv + "' is not a valid Level");
      }
      if (fn == "sel" || fn == "sa_mask") {
        if (nArgs != 1 || node.keywords) throw Error("Function '" + fn + "' expects a single argument");
        const FastVal arg = ev(node.kids[1]);
        if (arg.k != FastVal::SC || arg.sc.t != Q::STR) throw Error("Function '" + fn + "' argument must evaluate to a string");
        return FastVal::boolArr(fn == "sel" ? pathMaskBool(a, arg.sc.s) : saMaskBool(a, arg.sc.s));
      }
      if (nArgs != 0 || node.keywords) throw Error("Function '" + fn + "' does not accept arguments");
      vector<uint8_t> out(n, 0);
      if (fn == "has_nan_coord") {
        if (a.site.x.size() != n || a.site.y.size() != n || a.site.z.size() != n)
          throw Error("has_nan_coord() coordinate columns do not match AtomArray length");
        for (size_t i = 0; i < n; ++i) {
          out[i] = (std::isnan(a.site.x[i]) || std::isnan(a.site.y[i]) || std::isnan(a.site.z[i])) ? 1 : 0;
        }
      } else {
        for (const cif::Bond& b : a.bonds) {
          if (b.u < 0 || (size_t)b.u >= n || b.v < 0 || (size_t)b.v >= n)
            throw Error("has_bonds() bond endpoint out of range");
          out[(size_t)b.u] = 1;
          out[(size_t)b.v] = 1;
        }
      }
      return FastVal::boolArr(std::move(out));
    }
  }
  throw Error("Unsupported node type");
}

}  // namespace detail

// ---------------------------------------------------------------- the evaluator

inline Val evaluate(const Node& node, const atoms::AtomArray& a, int depth = 0) {
  return detail::toPublicVal(detail::evaluateFast(node, a, depth));
}

}  // namespace query

/**
 * `resolve_mask(atom_array, query)`: a condition's `select:` as the mask it names, or a refusal
 * naming the query - never a silent empty mask, because a condition the model is told is absent
 * is a different job from the one that was asked for.
 */
inline vector<uint8_t> evalSelection(const atoms::AtomArray& a, const string& expr) {
  try {
    const query::Node tree = query::Parser(expr).parse();
    return query::detail::ensureBoolMove(query::detail::evaluateFast(tree, a), a.n());
  } catch (const query::SyntaxError& e) {
    fprintf(stderr, "invalid selection '%s': %s\n", expr.c_str(), e.what());
  } catch (const std::exception& e) {
    fprintf(stderr, "selection '%s': %s\n", expr.c_str(), e.what());
  }
  exit(1);
}

}  // namespace selection
}  // namespace rfd4p
