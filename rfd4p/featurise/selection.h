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
#include <unordered_set>

namespace rfd4p {
namespace selection {

using std::string;
using std::vector;

/** `splitTopLevel`: split on `sep`, ignoring one inside `[...]` or quotes. */
inline vector<string> splitTopLevel(const string& s, char sep) {
  vector<string> parts;
  string buf;
  buf.reserve(std::min<size_t>(s.size(), 64));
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
      if (i == 0 || s[i - 1] != '\\') inDouble = !inDouble;
      buf += ch;
      continue;
    }
    if (!inSingle && !inDouble) {
      if (ch == '[' || ch == '(') ++depth;
      else if (ch == ']' || ch == ')') --depth;
      else if (ch == sep && depth == 0) { parts.push_back(std::move(buf)); buf.clear(); continue; }
    }
    buf += ch;
  }
  parts.push_back(std::move(buf));
  return parts;
}

inline std::string_view trimView(std::string_view v) {
  size_t lo = 0, hi = v.size();
  while (lo < hi && isspace((unsigned char)v[lo])) ++lo;
  while (hi > lo && isspace((unsigned char)v[hi - 1])) --hi;
  return v.substr(lo, hi - lo);
}

inline string trim(string v) {
  size_t lo = 0, hi = v.size();
  while (lo < hi && isspace((unsigned char)v[lo])) ++lo;
  while (hi > lo && isspace((unsigned char)v[hi - 1])) --hi;
  if (lo == 0 && hi == v.size()) return v;
  v.erase(hi);
  v.erase(0, lo);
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

namespace detail {
inline bool isDec(char c) { return c >= '0' && c <= '9'; }
inline bool isDecU(char c) { return isDec(c) || c == '_'; }
inline bool isHexU(char c) {
  return isDec(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F') || c == '_';
}
inline bool isOctU(char c) { return (c >= '0' && c <= '7') || c == '_'; }
inline bool isBinU(char c) { return c == '0' || c == '1' || c == '_'; }
inline bool isStrPrefix(char c) {
  return c == 'r' || c == 'R' || c == 'u' || c == 'U' ||
         c == 'b' || c == 'B' || c == 'f' || c == 'F';
}
inline bool matchesQ3(const string& s, size_t pos, char q) {
  return pos + 2 < s.size() && s[pos] == q && s[pos + 1] == q && s[pos + 2] == q;
}
}  // namespace detail

/** A Python number literal at `i` (query.js's one regex, by hand): its length, or 0. */
inline size_t numberLength(const string& s, size_t i, bool* complex) {
  const size_t n = s.size();
  *complex = false;
  size_t j = i;
  bool matched = false;
  if (i < n && s[i] == '0' && i + 2 < n) {
    const char p = s[i + 1];
    const char c2 = s[i + 2];
    if ((p == 'x' || p == 'X') && detail::isHexU(c2)) {
      j = i + 2;
      while (j < n && detail::isHexU(s[j])) ++j;
      matched = true;
    } else if ((p == 'o' || p == 'O') && detail::isOctU(c2)) {
      j = i + 2;
      while (j < n && detail::isOctU(s[j])) ++j;
      matched = true;
    } else if ((p == 'b' || p == 'B') && detail::isBinU(c2)) {
      j = i + 2;
      while (j < n && detail::isBinU(s[j])) ++j;
      matched = true;
    }
  }
  if (!matched) {
    if (i < n && detail::isDec(s[i])) {
      j = i;
      while (j < n && detail::isDecU(s[j])) ++j;
      if (j < n && s[j] == '.') ++j;
      while (j < n && detail::isDecU(s[j])) ++j;
    } else if (i + 1 < n && s[i] == '.' && detail::isDec(s[i + 1])) {
      j = i + 1;
      while (j < n && detail::isDecU(s[j])) ++j;
    } else {
      return 0;
    }
    if (j < n && (s[j] == 'e' || s[j] == 'E')) {
      size_t e = j + 1;
      if (e < n && (s[e] == '+' || s[e] == '-')) ++e;
      if (e < n && detail::isDec(s[e])) {
        ++e;
        while (e < n && detail::isDecU(s[e])) ++e;
        j = e;
      }
    }
  }
  if (j < n && (s[j] == 'j' || s[j] == 'J')) { *complex = true; ++j; }
  return j - i;
}

inline vector<Tok> tokenize(const string& src) {
  struct OpEntry { const char* s; size_t len; };
  static constexpr OpEntry OPS[] = {
      {"**", 2}, {"//", 2}, {"<<", 2}, {">>", 2}, {"<=", 2}, {">=", 2}, {"==", 2}, {"!=", 2},
      {"(", 1},  {")", 1},  {"[", 1},  {"]", 1},  {",", 1},  {"<", 1},  {">", 1},  {"&", 1},
      {"|", 1},  {"^", 1},  {"~", 1},  {"+", 1},  {"-", 1},  {"*", 1},  {"/", 1},  {"%", 1},
      {"@", 1},  {".", 1},  {":", 1}};
  vector<Tok> toks;
  toks.reserve(src.size() / 4 + 4);
  const size_t n = src.size();
  size_t i = 0;
  while (i < n) {
    const char c = src[i];
    if (isspace((unsigned char)c)) { ++i; continue; }
    // A string, with an optional prefix of one or two of r/u/b/f.
    size_t pl = 0;
    while (pl < 2 && i + pl < n && detail::isStrPrefix(src[i + pl])) ++pl;
    if (i + pl < n && (src[i + pl] == '\'' || src[i + pl] == '"')) {
      bool hasR = false, hasB = false, hasF = false;
      for (size_t k = 0; k < pl; ++k) {
        const char ch = (char)tolower((unsigned char)src[i + k]);
        if (ch == 'r') hasR = true;
        else if (ch == 'b') hasB = true;
        else if (ch == 'f') hasF = true;
      }
      const char quote = src[i + pl];
      size_t j = i + pl + 1;
      const bool triple = detail::matchesQ3(src, j - 1, quote);
      if (triple) j += 2;
      string body;
      bool closed = false;
      while (j < n) {
        if (src[j] == '\\' && j + 1 < n) { body += src[j]; body += src[j + 1]; j += 2; continue; }
        if (triple ? detail::matchesQ3(src, j, quote) : src[j] == quote) {
          closed = true;
          j += triple ? 3 : 1;
          break;
        }
        if (!triple && src[j] == '\n') break;
        body += src[j];
        ++j;
      }
      if (!closed) throw SyntaxError("unterminated string literal");
      if (hasB || hasF) throw Error(string("Unsupported node type: ") + (hasB ? "bytes" : "JoinedStr"));
      toks.push_back({Tok::STR, hasR ? std::move(body) : decodeEscapes(body), 0});
      i = j;
      continue;
    }
    bool complex = false;
    if (const size_t len = numberLength(src, i, &complex)) {
      if (complex) throw Error("Unsupported node type: complex");
      string text;
      text.reserve(len);
      for (size_t k = i; k < i + len; ++k) if (src[k] != '_') text += src[k];
      double v = 0;
      if (text.size() > 1 && text[0] == '0' &&
          (text[1] == 'x' || text[1] == 'X' || text[1] == 'o' || text[1] == 'O' ||
           text[1] == 'b' || text[1] == 'B')) {
        const char p = text[1];
        const int base = (p == 'x' || p == 'X') ? 16 : (p == 'o' || p == 'O') ? 8 : 2;
        for (size_t k = 2; k < text.size(); ++k) {
          const char ch = (char)tolower((unsigned char)text[k]);
          v = v * base + (detail::isDec(ch) ? ch - '0' : ch - 'a' + 10);
        }
      } else {
        v = strtod(text.c_str(), nullptr);
      }
      toks.push_back({Tok::NUM, std::move(text), v});
      i += len;
      continue;
    }
    if (isalpha((unsigned char)c) || c == '_') {
      size_t j = i;
      while (j < n && (isalnum((unsigned char)src[j]) || src[j] == '_')) ++j;
      string w = src.substr(i, j - i);
      const Tok::T kind = isKeyword(w) ? Tok::KW : Tok::NAME;
      toks.push_back({kind, std::move(w), 0});
      i = j;
      continue;
    }
    const OpEntry* op = nullptr;
    for (const OpEntry& o : OPS) {
      if (c == o.s[0] && (o.len == 1 || (i + 1 < n && src[i + 1] == o.s[1]))) { op = &o; break; }
    }
    if (!op) throw SyntaxError(string("invalid character '") + c + "'");
    toks.push_back({Tok::OP, string(op->s, op->len), 0});
    i += op->len;
  }
  toks.push_back({Tok::END, "", 0});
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
  enum K { CONST, LIST, TUPLE, NAME, COMPARE, BOOL, BINOP, UNARY, CALL } k = CONST;
  Q v;
  string id, op;
  vector<string> ops;
  vector<Node> kids;   // elts / values / comparators (after `left`) / args
  bool keywords = false;
  int height = 1;
};

inline Node makeNode(Node::K k) {
  Node n;
  n.k = k;
  return n;
}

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
    Node n = makeNode(Node::BOOL);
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
      Node n = makeNode(Node::UNARY);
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
    Node n = makeNode(Node::COMPARE);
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
      if (hit[1] == '\0' && (hit[0] == '&' || hit[0] == '|') &&
          left.k == Node::BINOP && left.op == hit) {
        left.height = checkHeight(std::max(left.height, right.height + 1));
        left.kids.push_back(std::move(right));
        continue;
      }
      Node n = makeNode(Node::BINOP);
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
      Node n = makeNode(Node::UNARY);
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
      Node n = makeNode(Node::BINOP);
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
        Node call = makeNode(Node::CALL);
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
    const Tok& t = peek();
    if (t.t == Tok::NUM) {
      const double d = t.d;
      ++p_;
      Node n = makeNode(Node::CONST);
      n.v = Q::num(d);
      return n;
    }
    if (t.t == Tok::STR) {
      string v;
      if (peek(1).t != Tok::STR) {
        v = t.v;
        ++p_;
      } else {
        while (peek().t == Tok::STR) { v += peek().v; ++p_; }
      }
      Node n = makeNode(Node::CONST);
      n.v = Q::str(std::move(v));
      return n;
    }
    if (t.t == Tok::KW && (t.v == "True" || t.v == "False" || t.v == "None")) {
      const bool isNone = (t.v == "None");
      const bool isTrue = (t.v == "True");
      ++p_;
      Node n = makeNode(Node::CONST);
      if (!isNone) n.v = Q::num(isTrue ? 1 : 0);
      return n;
    }
    if (t.t == Tok::NAME) {
      Node n = makeNode(Node::NAME);
      n.id = t.v;
      ++p_;
      return n;
    }
    if (isOp("(")) {
      ++p_;
      if (isOp(")")) { ++p_; return makeNode(Node::TUPLE); }
      Node first = expression();
      if (isOp(",")) {
        Node n = makeNode(Node::TUPLE);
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
      Node n = makeNode(Node::LIST);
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

namespace detail {
enum class CmpOp { EQ, NE, LT, LE, GT, GE, INVALID };
inline CmpOp parseCmpOp(const string& op) {
  if (op == "==") return CmpOp::EQ;
  if (op == "!=") return CmpOp::NE;
  if (op == "<") return CmpOp::LT;
  if (op == "<=") return CmpOp::LE;
  if (op == ">") return CmpOp::GT;
  if (op == ">=") return CmpOp::GE;
  return CmpOp::INVALID;
}
inline bool cmpFast(CmpOp c, const string& op, const Q& x, const Q& y) {
  if (c == CmpOp::EQ || c == CmpOp::NE) {
    bool eq;
    if (x.t == Q::NUL || y.t == Q::NUL) eq = x.t == y.t;
    else if (x.t != y.t) eq = false;
    else if (x.t == Q::NUM) eq = x.d == y.d;
    else if (x.t == Q::STR) eq = x.s == y.s;
    else eq = false;
    return c == CmpOp::EQ ? eq : !eq;
  }
  if (x.t == Q::NUL || y.t == Q::NUL || x.t != y.t || x.t == Q::OBJ) {
    throw Error("'" + op + "' not supported between these operand types");
  }
  if (x.t == Q::NUM) {
    return c == CmpOp::LT ? x.d < y.d : c == CmpOp::LE ? x.d <= y.d : c == CmpOp::GT ? x.d > y.d : x.d >= y.d;
  }
  return c == CmpOp::LT ? x.s < y.s : c == CmpOp::LE ? x.s <= y.s : c == CmpOp::GT ? x.s > y.s : x.s >= y.s;
}
inline vector<Q> boolsToQ(const vector<uint8_t>& b) {
  vector<Q> out(b.size());
  for (size_t i = 0; i < b.size(); ++i) out[i] = qb(b[i] != 0);
  return out;
}
}  // namespace detail

inline bool cmp(const string& op, const Q& x, const Q& y) {
  return detail::cmpFast(detail::parseCmpOp(op), op, x, y);
}

inline vector<Q> scalars(const Val& v) {
  if (v.k == Val::ARR) return v.arr;
  if (v.k == Val::LIST) {
    vector<Q> out;
    out.reserve(v.list.size());
    for (const Val& e : v.list) out.push_back(e.k == Val::SC ? e.sc : Q::obj());
    return out;
  }
  throw Error("Argument is not iterable");
}

namespace detail {
inline vector<Q> scalarsMove(Val&& v) {
  if (v.k == Val::ARR) return std::move(v.arr);
  if (v.k == Val::LIST) {
    vector<Q> out;
    out.reserve(v.list.size());
    for (Val& e : v.list) out.push_back(e.k == Val::SC ? std::move(e.sc) : Q::obj());
    return out;
  }
  throw Error("Argument is not iterable");
}
template <class F>
inline Val elementwiseFn(const Val& a, const Val& b, F&& f) {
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
  return elementwiseFn(a.k == Val::LIST ? arrv(scalars(a)) : a, b.k == Val::LIST ? arrv(scalars(b)) : b, f);
}
}  // namespace detail

inline Val elementwise(const Val& a, const Val& b, const std::function<Q(const Q&, const Q&)>& f) {
  return detail::elementwiseFn(a, b, f);
}

inline vector<uint8_t> ensureBool(const Val& v, size_t n) {
  if (v.k == Val::SC) return vector<uint8_t>(n, truthy(v.sc));
  if (v.k == Val::ARR) {
    if (v.arr.size() != n) {
      throw Error("Query resulted in mask of length " + std::to_string(v.arr.size()) +
                  ", but AtomArray has length " + std::to_string(n));
    }
    vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = truthy(v.arr[i]);
    return out;
  }
  const vector<Q> sc = scalars(v);
  if (sc.size() != n) {
    throw Error("Query resulted in mask of length " + std::to_string(sc.size()) +
                ", but AtomArray has length " + std::to_string(n));
  }
  vector<uint8_t> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = truthy(sc[i]);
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
    const std::string_view sv = trimView(q.s);
    if (sv.empty()) return 0;
    if (sv.size() == q.s.size()) {
      char* end = nullptr;
      const double v = strtod(q.s.c_str(), &end);
      return end && *end == 0 ? v : NAN;
    }
    const string t(sv);
    char* end = nullptr;
    const double v = strtod(t.c_str(), &end);
    return end && *end == 0 ? v : NAN;
  }
  return NAN;
}

namespace detail {
enum class RedKind { NONE, ALL, ANY, MAX, MIN, SUM, MEAN };
inline RedKind redKindOf(const string& name) {
  if (name == "all") return RedKind::ALL;
  if (name == "any") return RedKind::ANY;
  if (name == "max") return RedKind::MAX;
  if (name == "min") return RedKind::MIN;
  if (name == "sum") return RedKind::SUM;
  if (name == "mean") return RedKind::MEAN;
  return RedKind::NONE;
}
template <class Access>
inline Q reduceAccess(RedKind rk, size_t count, Access&& get) {
  switch (rk) {
    case RedKind::ALL:
      for (size_t i = 0; i < count; ++i) if (!truthy(get(i))) return qb(false);
      return qb(true);
    case RedKind::ANY:
      for (size_t i = 0; i < count; ++i) if (truthy(get(i))) return qb(true);
      return qb(false);
    case RedKind::MAX: {
      double m = -INFINITY;
      for (size_t i = 0; i < count; ++i) {
        const double v = toNumber(get(i));
        if (std::isnan(v)) return Q::num(NAN);
        if (v > m) m = v;
      }
      return Q::num(m);
    }
    case RedKind::MIN: {
      double m = INFINITY;
      for (size_t i = 0; i < count; ++i) {
        const double v = toNumber(get(i));
        if (std::isnan(v)) return Q::num(NAN);
        if (v < m) m = v;
      }
      return Q::num(m);
    }
    case RedKind::SUM: {
      double s = 0;
      for (size_t i = 0; i < count; ++i) s += toNumber(get(i));
      return Q::num(s);
    }
    case RedKind::MEAN: {
      double s = 0;
      for (size_t i = 0; i < count; ++i) s += toNumber(get(i));
      return Q::num(s / count);
    }
    default:
      return Q{};
  }
}
inline vector<Q> spreadSegmentsFast(const vector<int>& starts, size_t n, const vector<Q>& values,
                                    RedKind rk) {
  vector<Q> out(n);
  for (size_t s = 0; s < starts.size(); ++s) {
    const size_t a = starts[s], b = s + 1 < starts.size() ? starts[s + 1] : n;
    const Q r = reduceAccess(rk, b - a, [&](size_t k) -> const Q& { return values[a + k]; });
    for (size_t i = a; i < b; ++i) out[i] = r;
  }
  return out;
}
}  // namespace detail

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
      {"mean", [](const vector<Q>& xs) { double s = 0; for (const Q& x : xs) s += toNumber(x); return Q::num(s / xs.size()); }},
  };
  auto it = R.find(name);
  return it == R.end() ? nullptr : &it->second;
}

inline vector<Q> spreadSegments(const vector<int>& starts, size_t n, const vector<Q>& values,
                                const Reduction& reduce) {
  vector<Q> out(n);
  for (size_t s = 0; s < starts.size(); ++s) {
    const size_t a = starts[s], b = s + 1 < starts.size() ? starts[s + 1] : n;
    const Q r = reduce(vector<Q>(values.begin() + a, values.begin() + b));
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
  auto typeEq = [&](int t) {
    vector<Q> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = qb(ct[i] == t);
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
  auto backboneSet = [&](const std::unordered_set<int>& types, const std::unordered_set<string>& bb, bool inside) {
    vector<Q> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = qb(types.count(ct[i]) && (bb.count(an[i]) > 0) == inside);
    return out;
  };
  auto backboneEq = [&](int t, const std::unordered_set<string>& bb, bool inside) {
    vector<Q> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = qb(ct[i] == t && (bb.count(an[i]) > 0) == inside);
    return out;
  };
  auto minOcc = [&](const vector<int>& starts) {
    const auto& occ = a.site.occupancy;
    vector<Q> out(n);
    for (size_t s = 0; s < starts.size(); ++s) {
      const size_t lo = starts[s], hi = s + 1 < starts.size() ? starts[s + 1] : n;
      double m = INFINITY;
      for (size_t i = lo; i < hi; ++i) {
        const double v = (double)occ[i];
        if (std::isnan(v)) { m = NAN; break; }
        if (v < m) m = v;
      }
      const Q r = Q::num(m);
      for (size_t i = lo; i < hi; ++i) out[i] = r;
    }
    return out;
  };
  auto startsMask = [&](const vector<int>& starts) {
    vector<Q> out(n, qb(false));
    for (const int s : starts) out[s] = qb(true);
    return out;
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
  if (name == "res_min_occupancy") return minOcc(residueStarts(a));
  if (name == "token_min_occupancy") return minOcc(tokenStartsNoStop(a));
  if (name == "res_has_tip_atom") {
    const vector<int> starts = residueStarts(a);
    vector<Q> out(n);
    for (size_t s = 0; s < starts.size(); ++s) {
      const size_t lo = starts[s], hi = s + 1 < starts.size() ? starts[s + 1] : n;
      bool hit = false;
      for (size_t i = lo; i < hi; ++i) {
        auto it = Q_TIP_ATOM_NAMES.find(rn[i]);
        if (it != Q_TIP_ATOM_NAMES.end() && it->second.count(an[i])) { hit = true; break; }
      }
      const Q r = qb(hit);
      for (size_t i = lo; i < hi; ++i) out[i] = r;
    }
    return out;
  }
  if (name == "within_chain_res_idx") {
    // `get_within_group_res_idx`: a residue's ordinal within its chain (by `chain_iid` where
    // there is one), counted over residue starts.
    const vector<string>& group = a.ids.chainIid.size() == n ? a.ids.chainIid : a.site.chainId;
    vector<Q> out(n);
    std::unordered_map<std::string_view, int> seen;
    const vector<int> starts = residueStarts(a);
    seen.reserve(starts.size() / 8 + 4);
    for (size_t s = 0; s < starts.size(); ++s) {
      const size_t b = s + 1 < starts.size() ? starts[s + 1] : n;
      const int k = seen[group[starts[s]]]++;
      const Q qk = Q::num(k);
      for (size_t i = starts[s]; i < b; ++i) out[i] = qk;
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
  static const std::unordered_set<std::string_view> kStdRes = [] {
    std::unordered_set<std::string_view> s;
    for (const char* tok : tables::STANDARD_POLYMER_RESIDUES) s.insert(tok);
    return s;
  }();
  std::string_view tok;
  const std::string_view nv(name);
  if (nv.rfind("C_SEQ_PROB_", 0) == 0) tok = nv.substr(11);
  else if (nv.rfind("sequence-probability-", 0) == 0) tok = nv.substr(21);
  else if (nv.rfind("condition_sequence-probability-", 0) == 0 && nv.size() > 41 &&
           nv.compare(nv.size() - 10, 10, "_1_residue") == 0) {
    tok = nv.substr(31, nv.size() - 41);
  }
  if (!tok.empty() && kStdRes.count(tok)) {
    string full = "condition_sequence-probability-";
    full.append(tok.data(), tok.size());
    full.append("_1_residue");
    return {std::move(full), "float", Q::num(NAN)};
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
  enum class SaKind { ALL_TRUE, NOT_NAN_NUM, TRUTHY, DIFFERS };
  SaKind kind = SaKind::DIFFERS;
  Q def = spec.def;
  if (f == "condition_CoordinateGroup_1_atom" || f == "condition_index-group_1_token") {
    kind = SaKind::ALL_TRUE;
  } else if (f == "condition_sequence_1_residue") {
    def = Q::str(tables::Q_MASKED);
  } else if (f == "condition_cath-label_1_residue") {
    def = Q::str("x.x.x.x");
  } else if (f == "annotation_src-component_1_atom") {
    def = Q::str(".");
  } else if (f == "annotation_expsegmin_1_residue" || f == "annotation_expsegmax_1_residue") {
    def = Q::num(-1);
  } else if (f.rfind("condition_sequence-probability-", 0) == 0) {
    def = Q::num(NAN);
    kind = SaKind::NOT_NAN_NUM;
  } else if (spec.dtype == "bool") {
    kind = SaKind::TRUTHY;
  }
  if (kind == SaKind::ALL_TRUE) {
    std::fill(out.begin(), out.end(), qb(true));
    return out;
  }
  if (auto it = a.ann.ints.find(f); it != a.ann.ints.end() && it->second.size() == n) {
    const auto& col = it->second;
    if (kind == SaKind::NOT_NAN_NUM) { std::fill(out.begin(), out.end(), qb(true)); return out; }
    if (kind == SaKind::TRUTHY) {
      for (size_t i = 0; i < n; ++i) out[i] = qb(col[i] != 0);
      return out;
    }
    if (def.t == Q::NUM) {
      const double d = def.d;
      for (size_t i = 0; i < n; ++i) out[i] = qb((double)col[i] != d);
    } else {
      std::fill(out.begin(), out.end(), qb(true));
    }
    return out;
  }
  if (auto it = a.ann.strings.find(f); it != a.ann.strings.end() && it->second.size() == n) {
    const auto& col = it->second;
    if (kind == SaKind::NOT_NAN_NUM) { std::fill(out.begin(), out.end(), qb(true)); return out; }
    if (kind == SaKind::TRUTHY) {
      for (size_t i = 0; i < n; ++i) out[i] = qb(!col[i].empty());
      return out;
    }
    if (def.t == Q::STR) {
      const string& d = def.s;
      for (size_t i = 0; i < n; ++i) out[i] = qb(col[i] != d);
    } else {
      std::fill(out.begin(), out.end(), qb(true));
    }
    return out;
  }
  if (auto it = a.ann.floats.find(f); it != a.ann.floats.end() && it->second.size() == n) {
    const auto& col = it->second;
    if (kind == SaKind::NOT_NAN_NUM) {
      for (size_t i = 0; i < n; ++i) out[i] = qb(!std::isnan((double)col[i]));
      return out;
    }
    if (kind == SaKind::TRUTHY) {
      for (size_t i = 0; i < n; ++i) out[i] = qb((double)col[i] != 0);
      return out;
    }
    if (def.t == Q::NUM) {
      const double d = def.d;
      for (size_t i = 0; i < n; ++i) out[i] = qb(!((double)col[i] == d));
    } else {
      std::fill(out.begin(), out.end(), qb(true));
    }
    return out;
  }
  // Absent column: evaluate mask against `def` once.
  const bool hit = kind == SaKind::NOT_NAN_NUM ? !(def.t == Q::NUM && std::isnan(def.d))
                   : kind == SaKind::TRUTHY    ? truthy(def)
                                               : !cmp("==", def, def);
  std::fill(out.begin(), out.end(), qb(hit));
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

inline Field makeStarField() {
  Field f;
  f.star = true;
  return f;
}

inline vector<Field> parseField(const string& raw, bool isResId) {
  const string v = trim(raw);
  if (v == "*" || v.empty()) return {makeStarField()};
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
    out.reserve(items.size());
    for (const string& item : items) {
      if (item == "*") { out.push_back(makeStarField()); continue; }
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

/** `AtomSelectionStack.from_query(...).get_mask(raise_on_empty=False)`. */
inline vector<Q> pathMask(const atoms::AtomArray& a, const string& query) {
  const size_t n = a.n();
  struct CompiledStr {
    bool star = false;
    vector<string> vals;
    std::unordered_set<std::string_view> set;
    explicit CompiledStr(const vector<Field>& fs) {
      for (const Field& f : fs) { if (f.star) { star = true; return; } }
      vals.reserve(fs.size());
      for (const Field& f : fs) vals.push_back(f.s);
      if (vals.size() >= 8) {
        set.reserve(vals.size() * 2);
        for (const string& s : vals) set.insert(s);
      }
    }
    bool match(const string& x) const {
      if (star) return true;
      if (!set.empty()) return set.count(x) > 0;
      if (vals.size() == 1) return x == vals[0];
      for (const string& v : vals) if (x == v) return true;
      return false;
    }
  };
  struct CompiledId {
    bool star = false;
    vector<long long> singles;
    vector<std::pair<long long, long long>> ranges;
    std::unordered_set<long long> set;
    explicit CompiledId(const vector<Field>& fs) {
      for (const Field& f : fs) { if (f.star) { star = true; return; } }
      for (const Field& f : fs) {
        if (f.isRange) ranges.push_back({f.id, f.hi});
        else singles.push_back(f.id);
      }
      if (singles.size() >= 8) {
        set.reserve(singles.size() * 2);
        for (long long v : singles) set.insert(v);
      }
    }
    bool match(long long x) const {
      if (star) return true;
      for (const auto& r : ranges) if (x >= r.first && x <= r.second) return true;
      if (!set.empty()) return set.count(x) > 0;
      if (singles.size() == 1) return x == singles[0];
      for (long long v : singles) if (x == v) return true;
      return false;
    }
  };
  vector<uint8_t> out(n, 0);
  vector<string> tokens;
  {
    string buf;
    int depth = 0;
    for (const char ch : query) {
      if (ch == '[') ++depth;
      else if (ch == ']') --depth;
      if (ch == ',' && depth == 0) { tokens.push_back(std::move(buf)); buf.clear(); } else { buf += ch; }
    }
    tokens.push_back(std::move(buf));
  }
  for (string& token : tokens) {
    token = trim(std::move(token));
    if (token.empty()) continue;
    vector<string> parts;
    parts.reserve(5);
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
    const vector<Field> chainsF = parseField(parts[0], false), resNamesF = parseField(parts[1], false),
                        resIdsF = parseField(parts[2], true), atomNamesF = parseField(parts[3], false),
                        transF = parseField(parts[4], false);
    // `transformation_id` is "1" throughout: this port expands no assembly.
    bool transOk = false;
    for (const Field& f : transF) if (f.star || f.s == "1") { transOk = true; break; }
    if (!transOk) continue;
    const CompiledStr chains(chainsF), resNames(resNamesF), atomNames(atomNamesF);
    const CompiledId resIds(resIdsF);
    for (size_t i = 0; i < n; ++i) {
      if (out[i]) continue;
      if (!chains.match(a.site.chainId[i])) continue;
      if (!resNames.match(a.site.resName[i])) continue;
      if (!resIds.match(a.site.resId[i])) continue;
      if (!atomNames.match(a.site.atomName[i])) continue;
      out[i] = 1;
    }
  }
  return detail::boolsToQ(out);
}

// ---------------------------------------------------------------- the evaluator

inline Val evaluate(const Node& node, const atoms::AtomArray& a, int depth = 0) {
  if (depth > MAX_QUERY_DEPTH) throw Error("selection query exceeds maximum evaluation depth");
  const size_t n = a.n();
  auto ev = [&](const Node& x) { return evaluate(x, a, depth + 1); };
  switch (node.k) {
    case Node::CONST: return scv(node.v);
    case Node::LIST:
    case Node::TUPLE: {
      Val v;
      v.k = Val::LIST;
      for (const Node& e : node.kids) v.list.push_back(ev(e));
      return v;
    }
    case Node::NAME: {
      auto v = attribute(a, node.id);
      if (!v) throw Error("Name '" + node.id + "' is not defined");
      return arrv(std::move(*v));
    }
    case Node::COMPARE: {
      Val left = ev(node.kids[0]);
      std::optional<Val> result;
      for (size_t j = 0; j < node.ops.size(); ++j) {
        const string& op = node.ops[j];
        Val right = ev(node.kids[j + 1]);
        Val r;
        if (op == "in" || op == "not in") {
          if (right.k == Val::SC) throw Error("Argument is not iterable");
          const bool invert = op == "not in";
          const bool needRight = (j + 1 < node.ops.size());
          vector<Q> pool = needRight ? scalars(right) : detail::scalarsMove(std::move(right));
          if (left.k == Val::ARR) {
            // `np.isin` makes the pool ONE array first, and numpy types a list holding any
            // string as strings - so `res_id in [5, 6, '7']` matches nothing.
            bool anyStr = false;
            for (const Q& y : pool) if (y.t == Q::STR) { anyStr = true; break; }
            if (anyStr) {
              for (Q& y : pool) y = Q::str(jsString(y));
              vector<Q> out(left.arr.size());
              if (pool.size() >= 8) {
                std::unordered_set<std::string_view> set;
                set.reserve(pool.size() * 2);
                for (const Q& y : pool) set.insert(y.s);
                for (size_t i = 0; i < out.size(); ++i) {
                  const Q& x = left.arr[i];
                  const bool hit = (x.t == Q::STR) && (set.count(x.s) > 0);
                  out[i] = qb(hit != invert);
                }
              } else {
                for (size_t i = 0; i < out.size(); ++i) {
                  const Q& x = left.arr[i];
                  bool hit = false;
                  if (x.t == Q::STR) {
                    for (const Q& y : pool) if (x.s == y.s) { hit = true; break; }
                  }
                  out[i] = qb(hit != invert);
                }
              }
              r = arrv(std::move(out));
            } else {
              vector<Q> out(left.arr.size());
              if (pool.size() >= 8) {
                bool hasNull = false;
                std::unordered_set<double> numSet;
                numSet.reserve(pool.size() * 2);
                for (const Q& y : pool) {
                  if (y.t == Q::NUL) hasNull = true;
                  else if (y.t == Q::NUM && !std::isnan(y.d)) numSet.insert(y.d == 0.0 ? 0.0 : y.d);
                }
                for (size_t i = 0; i < out.size(); ++i) {
                  const Q& x = left.arr[i];
                  bool hit = false;
                  if (x.t == Q::NUL) hit = hasNull;
                  else if (x.t == Q::NUM && !std::isnan(x.d)) hit = numSet.count(x.d == 0.0 ? 0.0 : x.d) > 0;
                  out[i] = qb(hit != invert);
                }
              } else {
                for (size_t i = 0; i < out.size(); ++i) {
                  const Q& x = left.arr[i];
                  bool hit = false;
                  for (const Q& y : pool) if (detail::cmpFast(detail::CmpOp::EQ, "==", x, y)) { hit = true; break; }
                  out[i] = qb(hit != invert);
                }
              }
              r = arrv(std::move(out));
            }
          } else {
            // A scalar on the left is Python's own `in`, which does not coerce.
            const Q sc = left.k == Val::SC ? left.sc : Q::obj();
            bool hit = false;
            for (const Q& y : pool) if (detail::cmpFast(detail::CmpOp::EQ, "==", sc, y)) { hit = true; break; }
            r = scv(qb(hit != invert));
          }
        } else if (op == "is" || op == "is not") {
          throw Error("Unsupported comparison operator: " + op);
        } else {
          const detail::CmpOp cop = detail::parseCmpOp(op);
          r = detail::elementwiseFn(left, right, [&](const Q& x, const Q& y) {
            return qb(detail::cmpFast(cop, op, x, y));
          });
        }
        result = result
                     ? detail::elementwiseFn(*result, r, [](const Q& x, const Q& y) { return qb(truthy(x) && truthy(y)); })
                     : std::move(r);
        if (j + 1 < node.ops.size()) left = std::move(right);
      }
      return std::move(*result);
    }
    case Node::BOOL: {
      const bool isAnd = (node.op == "and");
      vector<uint8_t> acc = ensureBool(ev(node.kids[0]), n);
      for (size_t k = 1; k < node.kids.size(); ++k) {
        const vector<uint8_t> v = ensureBool(ev(node.kids[k]), n);
        if (isAnd) {
          for (size_t i = 0; i < n; ++i) acc[i] = (uint8_t)(acc[i] && v[i]);
        } else {
          for (size_t i = 0; i < n; ++i) acc[i] = (uint8_t)(acc[i] || v[i]);
        }
      }
      return arrv(detail::boolsToQ(acc));
    }
    case Node::BINOP: {
      if (node.op != "&" && node.op != "|") throw Error("Unsupported binary operation: " + node.op);
      const bool isAnd = (node.op == "&");
      vector<uint8_t> acc = ensureBool(ev(node.kids[0]), n);
      for (size_t k = 1; k < node.kids.size(); ++k) {
        const vector<uint8_t> rhs = ensureBool(ev(node.kids[k]), n);
        if (isAnd) {
          for (size_t i = 0; i < n; ++i) acc[i] = (uint8_t)(acc[i] && rhs[i]);
        } else {
          for (size_t i = 0; i < n; ++i) acc[i] = (uint8_t)(acc[i] || rhs[i]);
        }
      }
      return arrv(detail::boolsToQ(acc));
    }
    case Node::UNARY: {
      Val v = ev(node.kids[0]);
      if (node.op == "not" || node.op == "~") {
        vector<uint8_t> b = ensureBool(v, n);
        for (auto& x : b) x = !x;
        return arrv(detail::boolsToQ(b));
      }
      const bool isPlus = (node.op == "+");
      auto check = [&](const Q& x) {
        if (x.t == Q::STR) throw Error("bad operand type for unary " + node.op + ": 'str'");
        if (isPlus) return x;
        return Q::num(-toNumber(x));
      };
      if (v.k == Val::SC) return scv(check(v.sc));
      vector<Q> out = detail::scalarsMove(std::move(v));
      for (Q& x : out) x = check(x);
      return arrv(std::move(out));
    }
    case Node::CALL: {
      const Node& func = node.kids[0];
      const size_t nArgs = node.kids.size() - 1;
      auto argAt = [&](size_t idx) -> const Node& { return node.kids[idx + 1]; };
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
        const Val level = ev(argAt(0));
        Val data = ev(argAt(1));
        const Val red = ev(argAt(2));
        if (level.k != Val::SC || level.sc.t != Q::STR) throw Error("apply_and_spread() level must be a string");
        if (red.k != Val::SC || red.sc.t != Q::STR) throw Error("apply_and_spread() reduction must be a string");
        const detail::RedKind rk = detail::redKindOf(red.sc.s);
        if (rk == detail::RedKind::NONE) throw Error("Unknown apply_and_spread() reduction '" + red.sc.s + "'");
        if (data.k == Val::SC) {
          throw Error("apply_and_spread() data must have one value per atom");
        }
        const vector<Q> values = detail::scalarsMove(std::move(data));
        if (values.size() != n) {
          throw Error("apply_and_spread() data must have one value per atom");
        }
        const string& lv = level.sc.s;
        if (lv == "atom") throw Error("Apply and spread does not make sense for atom level.");
        if (lv == "residue") return arrv(detail::spreadSegmentsFast(residueStarts(a), n, values, rk));
        if (lv == "token") return arrv(detail::spreadSegmentsFast(tokenStartsNoStop(a), n, values, rk));
        if (lv == "system") {
          const Q r = detail::reduceAccess(rk, n, [&](size_t k) -> const Q& { return values[k]; });
          return arrv(vector<Q>(n, r));
        }
        if (lv == "chain") {
          const vector<string>& key = a.ids.chainIid.size() == n ? a.ids.chainIid : a.site.chainId;
          std::unordered_map<std::string_view, vector<size_t>> groups;
          for (size_t i = 0; i < n; ++i) groups[key[i]].push_back(i);
          vector<Q> spread(n);
          for (const auto& kv : groups) {
            const auto& idx = kv.second;
            const Q r = detail::reduceAccess(rk, idx.size(), [&](size_t k) -> const Q& { return values[idx[k]]; });
            for (const size_t i : idx) spread[i] = r;
          }
          return arrv(std::move(spread));
        }
        if (lv == "molecule") {
          if (a.ids.moleculeId.size() != n) throw Error("no molecule_id annotation");
          std::unordered_map<int, vector<size_t>> groups;
          for (size_t i = 0; i < n; ++i) groups[a.ids.moleculeId[i]].push_back(i);
          vector<Q> spread(n);
          for (const auto& kv : groups) {
            const auto& idx = kv.second;
            const Q r = detail::reduceAccess(rk, idx.size(), [&](size_t k) -> const Q& { return values[idx[k]]; });
            for (const size_t i : idx) spread[i] = r;
          }
          return arrv(std::move(spread));
        }
        throw Error("'" + lv + "' is not a valid Level");
      }
      if (fn == "sel" || fn == "sa_mask") {
        if (nArgs != 1 || node.keywords) throw Error("Function '" + fn + "' expects a single argument");
        const Val arg = ev(argAt(0));
        if (arg.k != Val::SC || arg.sc.t != Q::STR) throw Error("Function '" + fn + "' argument must evaluate to a string");
        return arrv(fn == "sel" ? pathMask(a, arg.sc.s) : saMask(a, arg.sc.s));
      }
      if (nArgs != 0 || node.keywords) throw Error("Function '" + fn + "' does not accept arguments");
      vector<Q> out(n, qb(false));
      if (fn == "has_nan_coord") {
        for (size_t i = 0; i < n; ++i) {
          out[i] = qb(std::isnan(a.site.x[i]) || std::isnan(a.site.y[i]) || std::isnan(a.site.z[i]));
        }
      } else {
        for (const cif::Bond& b : a.bonds) { out[b.u] = qb(true); out[b.v] = qb(true); }
      }
      return arrv(std::move(out));
    }
  }
  throw Error("Unsupported node type");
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
    return query::ensureBool(query::evaluate(tree, a), a.n());
  } catch (const query::SyntaxError& e) {
    fprintf(stderr, "invalid selection '%s': %s\n", expr.c_str(), e.what());
  } catch (const std::exception& e) {
    fprintf(stderr, "selection '%s': %s\n", expr.c_str(), e.what());
  }
  exit(1);
}

}  // namespace selection
}  // namespace rfd4p
