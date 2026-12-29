// QPoW field-form gate (tests/qpow-host.js, DEVELOPMENT.md): every device field form of sycl/qpow/poseidon2.h
// (neg_square, neg_mul, the internal rows' diag_row with row_sums, fold after acc_add, and the bridge's
// acc_shl and add_rc) passes it before it ships.
//   qpow-field <qpow-ptx.ptx> [W = 8] [counters = 0]
// 1. The PTX of tests/native/qpow-ptx.cu runs in an interpreter with the carry flag ptxas implements (subc is
//    a + ~b + CF, so an add.cc followed by subc subtracts 1 - carry). With 32-bit words each form must equal the host
//    device model (MOM_QPOW_DEVICE_MODEL) bit for bit on random and edge-biased operands.
// 2. The same PTX with its words cut to W bits (phi = 2^W, p = phi^2 - phi + 1 keeps phi^2 = phi - 1 and phi^3 = -1)
//    is checked against the exact residue, exhaustively where the operands fit, else sampled: a form that slips at rate
//    c * 2^-W there slips at about c * 2^-32 per operation on the device (c of a rarer slip class falls as W grows, so
//    a small W over-predicts).
// 3. The device model's search words over `counters` counters of two midstates are compared with the exact ones: the
//    divergence must stay below 1e-6 per hash and within 2x of the count the c values predict.
// Built twice: with MOM_QPOW_FIELD_EXACT for the exact search path, then with the device model for the rest.
#if defined(MOM_QPOW_FIELD_EXACT)
#define mom_qpow     mom_qpow_exact
#define search_words exact_words
#else
#define search_words model_words
#endif
#include "../../sycl/qpow/poseidon2.h"

#include "test-threads.h"
#include <atomic>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <sstream>

// Top hash words (as in qpow-host.cpp) of counters first .. first + n - 1, all in one segment, after header || high.
void search_words(const uint8_t* header, const uint8_t* high, const uint64_t first, const unsigned n, uint64_t* out) {
  using namespace mom_qpow;
  uint64_t mid[12];
  midstate(header, high, mid);
  Steps steps;
  const Segment g = segment_setup(mid, first >> kSegmentBits, steps);
  for (unsigned i = 0; i < n; ++i) {
    const uint32_t t = static_cast<uint32_t>((first + i) & kSegmentMask);
    uint64_t o0, o4;
    item_boxes(g, t >> kStepBits, o0, o4);
    out[i] = bswap64(first_word(g, o0, o4, steps, t & ((1u << kStepBits) - 1)));
  }
}

#if !defined(MOM_QPOW_FIELD_EXACT)
void exact_words(const uint8_t*, const uint8_t*, uint64_t, unsigned, uint64_t*);

using u128 = unsigned __int128;
static uint64_t ones(const unsigned bits) { return bits >= 64 ? ~0ull : (1ull << bits) - 1; }

// One PTX function decoded for W-bit words (.u32 ops act on W bits, .u64 ops on 2W): numbered registers, immediates
// as preset registers. Immediates scale with W only where their meaning is clear (all-ones words, shift counts).
// Only the straight-line ops the forms use are known (predicates are registers of 0 or 1, and a guarded op runs only
// where its guard holds); any other op or a signed type other than in add and sub (the same bits) throws. Special
// registers read as zero (%ctaid.y is zero in the kernel's one-dimensional grid).
struct Ptx {
  enum Op { kLd, kSt, kMov, kSplit, kJoin, kAdd, kSub, kMadLo, kMadHi, kWide, kShl, kShr, kShf, kNot, kEq, kNe, kSel };
  struct Insn {
    Op op;
    unsigned w;  // operand width in bits (cvt: the destination's)
    bool cc, ci; // writes the carry flag, reads it
    int d, d2, s[3];
    int guard;   // the guarding predicate register, or 0 (reads as zero) with `unless` for none
    bool unless; // runs where the guard is 0
  };
  static constexpr size_t kRegisters = 256;
  unsigned W;
  std::vector<Insn> code;
  std::vector<uint64_t> init{0}; // register 0 reads as zero
  std::map<std::string, int> names;

  int reg(const std::string& name) {
    const auto it = names.find(name);
    if (it != names.end()) return it->second;
    init.push_back(0);
    return names[name] = static_cast<int>(init.size() - 1);
  }
  // 0xffffffff is eps and -1 all ones at any W (-2 and -3 all ones less 1 and 2), -eps and -2 eps (kP and kNeg2e as
  // signed 64-bit) the same multiples of eps; at W < 32 only shift counts 31, 32 and 63 have a clear image.
  int imm(const std::string& token, const unsigned w) {
    const bool negative = token[0] == '-';
    uint64_t v = std::stoull(token.substr(negative), nullptr, 0);
    const bool eps_multiple = negative && (v == 0xffffffffull || v == 0x1fffffffeull);
    if (eps_multiple) v = v / 0xffffffffull * ones(W);
    uint64_t x = negative ? (0 - v) & ones(w) : v == 0xffffffffull ? ones(W) : v;
    if (W < 32 && (negative ? v > 3 && !eps_multiple : v > 2 && v != 0xffffffffull)) {
      if (v != 31 && v != 32 && v != 63)
        throw std::runtime_error("immediate " + token + " at W = " + std::to_string(W));
      x = v == 31 ? W - 1 : v == 32 ? W : 2 * W - 1;
    }
    init.push_back(x);
    return static_cast<int>(init.size() - 1);
  }
  int operand(const std::string& t, const unsigned w) {
    return (t[0] == '-' || (t[0] >= '0' && t[0] <= '9')) ? imm(t, w) : reg(t);
  }

  Ptx(const std::string& text, const std::string& function, const unsigned word) : W(word) {
    const size_t at = text.find(" " + function + "(");
    if (at == std::string::npos) throw std::runtime_error("no PTX function " + function);
    std::istringstream lines(text.substr(text.find("\n{", at) + 2));
    std::string line;
    for (int depth = 0; std::getline(lines, line);) {
      line = line.substr(0, line.find("//"));
      line.erase(0, line.find_first_not_of(" \t"));
      line.erase(line.find_last_not_of(" \t;") + 1);
      if (line == "{") ++depth;
      if (line == "}" && depth-- == 0) break;
      if (line.empty() || line[0] == '{' || line[0] == '}' || line[0] == '.' || line == "ret") continue;
      decode(line);
    }
    if (init.size() > kRegisters) throw std::runtime_error(function + " needs more registers");
  }

  void decode(std::string line) {
    Insn in{kMov, 0, false, false, 0, 0, {0, 0, 0}, 0, true};
    if (line[0] == '@') { // @p or @!p
      const size_t end = line.find_first_of(" \t");
      in.unless = line[1] == '!';
      in.guard = reg(line.substr(1 + in.unless, end - 1 - in.unless));
      line.erase(0, line.find_first_not_of(" \t", end));
    }
    const size_t space = line.find_first_of(" \t");
    std::vector<std::string> mod, args;
    std::istringstream parts(line.substr(0, space));
    for (std::string p; std::getline(parts, p, '.');) mod.push_back(p);
    std::string rest = line.substr(space), arg;
    for (char ch : rest + ",") { // split at commas outside braces, dropping spaces
      if (ch == ',' && (arg.empty() || arg[0] != '{' || arg.back() == '}')) {
        args.push_back(arg);
        arg.clear();
      } else if (ch != ' ' && ch != '\t') arg += ch;
    }
    const std::string base = mod[0], type = mod.back();
    const auto has = [&](const char* m) { return std::find(mod.begin(), mod.end(), m) != mod.end(); };
    const auto width = [&](const std::string& t) { return t.size() > 1 && t.substr(1) == "64" ? 2 * W : W; };
    if (type[0] == 's' && base != "add" && base != "sub") throw std::runtime_error("signed PTX op " + line);
    in.w = width(type);
    in.cc = has("cc");
    in.ci = base == "addc" || base == "subc" || base == "madc";
    const auto src = [&](const unsigned i, const unsigned w) { return operand(args[i], w); };
    if (base == "ld" || base == "st") { // parameters: [f_param_K] -> input K, [func_retval0] -> the result
      const std::string& slot = args[base == "ld" ? 1 : 0];
      const size_t k = slot.rfind('_');
      in.op = base == "ld" ? kLd : kSt;
      in.d = base == "ld" ? reg(args[0]) : 0;
      in.s[0] = base == "ld" ? std::stoi(slot.substr(k + 1)) : src(1, in.w);
      code.push_back(in);
      return;
    }
    if (base == "mov" && (args[0][0] == '{' || args[1][0] == '{')) {
      const bool split = args[0][0] == '{';
      const std::string& pair = args[split ? 0 : 1];
      const size_t comma = pair.find(',');
      in.op = split ? kSplit : kJoin;
      in.d = split ? reg(pair.substr(1, comma - 1)) : reg(args[0]);
      in.d2 = split ? reg(pair.substr(comma + 1, pair.size() - comma - 2)) : 0;
      in.s[0] = split ? reg(args[1]) : reg(pair.substr(1, comma - 1));
      in.s[1] = split ? 0 : reg(pair.substr(comma + 1, pair.size() - comma - 2));
      code.push_back(in);
      return;
    }
    static const std::map<std::string, Op> kOps = {{"mov", kMov}, {"cvt", kMov},  {"add", kAdd}, {"addc", kAdd},
                                                   {"sub", kSub}, {"subc", kSub}, {"shl", kShl}, {"shr", kShr},
                                                   {"shf", kShf}, {"not", kNot},  {"selp", kSel}};
    if (base == "mul" || base == "mad" || base == "madc") // mul is mad with the zero register as addend
      in.op = has("wide") ? kWide : has("hi") ? kMadHi : kMadLo;
    else if (base == "setp" && (mod[1] == "eq" || mod[1] == "ne")) in.op = mod[1] == "eq" ? kEq : kNe;
    else if (kOps.count(base)) in.op = kOps.at(base);
    else throw std::runtime_error("PTX op " + line);
    const unsigned sw = in.op == kWide ? W : in.w; // mul.wide reads W-bit words
    in.d = reg(args[0]);
    for (unsigned i = 1; i < args.size(); ++i) in.s[i - 1] = src(i, i == 3 && in.op == kWide ? 2 * W : sw);
    if (base == "cvt") in.w = width(mod[1]); // cvt.<to>.<from> zero-extends
    code.push_back(in);
  }

  uint64_t run(const uint64_t* const input) const {
    uint64_t r[kRegisters];
    std::copy(init.begin(), init.end(), r);
    uint64_t cf = 0, out = 0;
    for (const Insn& in : code) {
      if ((r[in.guard] != 0) == in.unless) continue;
      const uint64_t m = ones(in.w), a = r[in.s[0]], b = r[in.s[1]], c = r[in.s[2]];
      const u128 p = static_cast<u128>(a) * b;
      u128 t = 0;
      switch (in.op) {
      case kLd: r[in.d] = input[in.s[0]] & m; continue;
      case kSt: out = a; continue;
      case kSplit: r[in.d] = a & ones(W), r[in.d2] = a >> W; continue;
      case kJoin: r[in.d] = a | b << W; continue;
      case kMov: t = a; break;
      case kAdd: t = static_cast<u128>(a) + b + (in.ci ? cf : 0); break;
      case kSub: t = static_cast<u128>(a) + (~b & m) + (in.ci ? cf : 1); break;
      case kMadLo: t = (p & m) + c + (in.ci ? cf : 0); break;
      case kMadHi: t = (p >> in.w) + c + (in.ci ? cf : 0); break;
      case kWide: r[in.d] = static_cast<uint64_t>((p + c) & ones(2 * W)); continue;
      case kShl: t = b >= in.w ? 0 : static_cast<u128>(a) << b; break;
      case kShr: t = b < in.w ? a >> b : 0; break;
      case kShf: t = (static_cast<u128>(b) << in.w | a) << (c > in.w ? in.w : c) >> in.w; break; // shf.l.clamp
      case kNot: t = ~a; break;
      case kEq: r[in.d] = a == b; continue;
      case kNe: r[in.d] = a != b; continue;
      case kSel: t = c ? a : b; break;
      }
      r[in.d] = static_cast<uint64_t>(t & m);
      if (in.cc) cf = static_cast<uint64_t>(t >> in.w) & 1;
    }
    return out;
  }
};

// Operands for the W = 32 comparison: random, or biased to the carry and borrow edges of 2W-bit words.
static uint64_t edge(std::mt19937_64& g, const unsigned W) {
  const uint64_t m2 = ones(2 * W), eps = ones(W), p = m2 - eps + 1;
  const uint64_t special[] = {0, 1, eps, eps + 1, p - 1, p, p + 1, m2, m2 - eps, 1ull << (2 * W - 1)};
  switch (g() % 6) {
  case 0: return g() & m2;
  case 1: return special[g() % 10];
  case 2: return g() & eps;
  case 3: return (g() & eps) << W;
  case 4: return m2 - (g() & ones(1 + g() % (W + 2)));
  default: return (g() & 0xff) << (2 * W - 8) | (g() & 0xff);
  }
}

// The forms under test and their operands: f a field word (2W bits), r the constants of an internal row (u + 2^W v,
// then w + 2^W z: a row of kDiagRows of the form's kind at W = 32, else any with u + w <= 2^W - 2, or u and w any on
// a wide row, and v + z <= 2^W - 4), l the low words of a sum, m and h its high word (internal row sums: 0-12; external
// fold samples: below 14). f_fold adds a word before folding. f_add_rc shifts a sum (high word b below 4) and adds a
// word and a constant k. Both the rows and add_rc must give the exact residue, at W = 32 too.
enum Kind { kNegSquare, kNegMul, kRow, kWideRow, kNeg0Row, kNeg1Row, kFold, kAddRc };
struct Form {
  const char *name, *kinds;
  Kind kind;
};
static const Form kForms[] = {{"f_neg_square", "f", kNegSquare},  {"f_neg_mul", "ff", kNegMul},
                              {"f_diag_plain", "frrlm", kRow},    {"f_diag_wide", "frrlm", kWideRow},
                              {"f_diag_neg0", "frrlm", kNeg0Row}, {"f_diag_neg1", "frrlm", kNeg1Row},
                              {"f_fold", "fhf", kFold},           {"f_add_rc", "fbfk", kAddRc}};
static bool is_row(const Kind k) { return k == kRow || k == kWideRow || k == kNeg0Row || k == kNeg1Row; }
static bool is_exact_form(const Kind k) { return is_row(k) || k == kAddRc; }

static uint64_t exact(const Kind kind, const uint64_t* x, const unsigned W) {
  const uint64_t p = ones(2 * W) - ones(W) + 1, w = ones(W);
  if (kind == kAddRc) {
    const u128 v = (((u128{x[1]} << (2 * W)) + x[0]) << 2) + x[2] + x[3];
    return static_cast<uint64_t>(v % p);
  }
  if (is_row(kind)) {
    const u128 x0 = kind == kNeg0Row ? (~x[0] & w) : (x[0] & w),
               x1 = kind == kNeg1Row ? (~(x[0] >> W) & w) : (x[0] >> W);
    const u128 dot = x0 * (x[1] & w) + x1 * (x[2] & w) + w * (x0 * (x[1] >> W) + x1 * (x[2] >> W));
    const u128 c = (u128{x[4]} << (2 * W)) + x[3] + (u128{1} << W);
    return static_cast<uint64_t>((dot + c) % p);
  }
  const u128 v = kind == kFold ? (static_cast<u128>(x[1]) << 2 * W) + x[0] + x[2]
                               : static_cast<u128>(x[0]) * x[kind == kNegMul ? 1 : 0];
  const uint64_t r = static_cast<uint64_t>(v % p);
  return kind != kFold && r ? p - r : r;
}
static uint64_t model(const Kind kind, const uint64_t* x) {
  using namespace mom_qpow;
  if (kind == kNegSquare) return neg_square(x[0]);
  if (kind == kNegMul) return neg_mul(x[0], x[1]);
  if (kind == kFold) return fold(acc_add(Acc{x[0], static_cast<uint32_t>(x[1])}, x[2]));
  if (kind == kAddRc) return add_rc(acc_add(acc_shl<2>(Acc{x[0], static_cast<uint32_t>(x[1])}), x[2]), x[3]);
  const DiagRow k{static_cast<uint32_t>(x[1]),
                  static_cast<uint32_t>(x[1] >> 32),
                  static_cast<uint32_t>(x[2]),
                  static_cast<uint32_t>(x[2] >> 32),
                  kind == kNeg0Row,
                  kind == kNeg1Row,
                  kind != kRow};
  return diag_row(x[0], k, row_sums(Acc{x[3], static_cast<uint32_t>(x[4])}));
}

// Operands of a form: the f and r words from `index` when enumerating them all, else uniform or with the f and l
// words biased to their edges.
static void draw(const Form& form, uint64_t* x, uint64_t index, const bool all, const bool biased, std::mt19937_64& g,
                 const unsigned W) {
  for (unsigned k = 0; form.kinds[k]; ++k) {
    const char kind = form.kinds[k];
    uint64_t v = g() & ones(2 * W);
    if (all && (kind == 'f' || kind == 'r')) v = index & ones(2 * W), index >>= 2 * W;
    else if (biased && (kind == 'f' || kind == 'l')) v = edge(g, W);
    if (kind == 'r') { // u (or w) below 2^(W-1) unless wide, v (or z) below 2^(W-1) - 1
      const uint64_t half = 1ull << (W - 1), lo = v & ones(W);
      v = (form.kind != kRow ? lo : lo % half) | ((v >> W) % (half - 1)) << W;
    } else if (kind == 'k') { // add_rc constant for shifted sum high word <= 16
      const uint64_t w = ones(W), klo = 16 + (v & w) % (w - 15), khi = (v >> W) % (w - 16);
      v = khi << W | klo;
    }
    x[k] = kind == 'm' ? g() % 13 : kind == 'h' ? g() % 14 : kind == 'b' ? g() % 4 : v;
  }
  if (W == 32 && is_row(form.kind)) {
    const mom_qpow::DiagRow* row;
    do row = &mom_qpow::kDiagRows.row[g() % 12];
    while (row->neg0 != (form.kind == kNeg0Row) || row->neg1 != (form.kind == kNeg1Row) ||
           row->wide != (form.kind != kRow));
    x[1] = uint64_t{row->v} << 32 | row->u;
    x[2] = uint64_t{row->z} << 32 | row->w;
  }
}

// Runs body(begin, end, random) over [0, n) on all hardware threads and sums its results.
template <class Body> static uint64_t parallel(const uint64_t n, const Body& body) {
  const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
  std::atomic<uint64_t> sum{0};
  test::run_threads(threads, [&](unsigned t) {
    std::mt19937_64 random(t + 1);
    sum += body(n * t / threads, n * (t + 1) / threads, random);
  });
  return sum;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: qpow-field <qpow-ptx.ptx> [W] [counters]\n");
    return 2;
  }
  std::ifstream file(argv[1]);
  const std::string ptx((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  const unsigned W = argc > 2 ? std::atoi(argv[2]) : 8;
  const uint64_t counters = argc > 3 ? std::strtoull(argv[3], nullptr, 0) : 0;
  int failures = 0;

  double c[std::size(kForms)];
  for (unsigned f = 0; f < std::size(kForms); ++f) {
    const Form& form = kForms[f];
    const Ptx full(ptx, form.name, 32), small(ptx, form.name, W);
    const uint64_t samples = 2000000,
                   differ = parallel(samples, [&](uint64_t i, const uint64_t end, std::mt19937_64& g) {
      uint64_t x[5] = {}, n = 0;
      for (; i < end; ++i) {
        draw(form, x, 0, false, i % 2, g, 32);
        const uint64_t r = full.run(x);
        n += r != model(form.kind, x) || (is_exact_form(form.kind) && r % mom_qpow::kP != exact(form.kind, x, 32));
      }
      return n;
    });
    unsigned words = 0;
    for (const char* k = form.kinds; *k; ++k) words += *k == 'f' || *k == 'r';
    const bool all = 2 * W * words <= 28;
    const uint64_t cases = all ? 1ull << 2 * W * words : 1ull << 28;
    const uint64_t slips = parallel(cases, [&](uint64_t i, const uint64_t end, std::mt19937_64& g) {
      uint64_t x[5] = {}, n = 0;
      for (; i < end; ++i) {
        draw(form, x, i, all, false, g, W);
        n += small.run(x) % (ones(2 * W) - ones(W) + 1) != exact(form.kind, x, W);
      }
      return n;
    });
    // A fold slips in proportion to its high word (mean 7: 6.5 plus the carry of the added word): c is per unit of it.
    c[form.kind] = static_cast<double>(slips) / cases * (1ull << W) / (form.kinds[1] == 'h' ? 7.0 : 1.0);
    std::printf("%-12s PTX against the device model at W = 32: %llu of %llu differ; at W = %u %llu of %llu operands%s "
                "slip, c = %.4f%s\n",
                form.name, static_cast<unsigned long long>(differ), static_cast<unsigned long long>(samples), W,
                static_cast<unsigned long long>(slips), static_cast<unsigned long long>(cases), all ? " (all)" : "",
                c[form.kind], form.kinds[1] == 'h' ? " per unit of the high word" : "");
    if (differ || (is_exact_form(form.kind) && slips)) ++failures;
  }

  // Lazy operations per search hash (first_word): 226 S-boxes of two squares and two multiplies (the first round's two
  // once per work-item, where a slip takes all its 64 counters: the same count), 13 external layers, each with 12
  // output folds of weight-28 sums plus a constant (mean high word 14), and the first round's 12 folds of E of its four
  // varying S-box outputs plus the segment's part (mean high word 38.5 in all): 2223 units of the high word.
  // The 528 rows of the internal rounds (44 x 12) and the bridge
  // between the third and fourth permutations (add_rc) reduce exactly.
  const double per_hash = (452 * c[kNegSquare] + 452 * c[kNegMul] + 2223 * c[kFold]) / 4294967296.0;
  std::printf("predicted divergence per hash %.3e\n", per_hash);
  if (per_hash > 1e-6) ++failures;
  if (counters) {
    // Counters 0 .. counters / 2 - 1 at a zero header and nonce half (the pins of qpow-host.cpp), then a random one.
    uint8_t blob[2][64] = {};
    std::mt19937_64 random(1);
    for (auto& b : blob[1]) b = static_cast<uint8_t>(random());
    const uint64_t half = counters / 2, chunk = 4096; // chunks never cross a segment edge
    std::mutex lock;
    const uint64_t differ = parallel(2 * half / chunk, [&](uint64_t i, const uint64_t end, std::mt19937_64&) {
      uint64_t exact[chunk], model[chunk], n = 0;
      for (; i < end; ++i) {
        const unsigned set = i >= half / chunk;
        const uint64_t first = (i - set * (half / chunk)) * chunk;
        exact_words(blob[set], blob[set] + 32, first, chunk, exact);
        model_words(blob[set], blob[set] + 32, first, chunk, model);
        for (unsigned j = 0; j < chunk; ++j) {
          if (exact[j] == model[j]) continue;
          ++n;
          const std::lock_guard<std::mutex> guard(lock);
          std::printf("  %s midstate counter %llu: exact %016llx model %016llx\n", set ? "random" : "zero",
                      static_cast<unsigned long long>(first + j), static_cast<unsigned long long>(exact[j]),
                      static_cast<unsigned long long>(model[j]));
        }
      }
      return n;
    });
    const double predicted = per_hash * 2 * half;
    std::printf("%llu of %llu counters differ (%.3e), predicted %.1f\n", static_cast<unsigned long long>(differ),
                static_cast<unsigned long long>(2 * half), static_cast<double>(differ) / (2 * half), predicted);
    if (differ > 1e-6 * 2 * half || differ > 2 * predicted + 3 || 2 * differ + 3 < predicted) ++failures;
  }
  std::printf(failures ? "FAIL qpow field gate\n" : "PASS qpow field gate\n");
  return failures;
}
#endif
