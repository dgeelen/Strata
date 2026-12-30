// src/ngram/ple_reader_second_test.cpp - PleReader::open_second: a second copy of the table on another drive takes part in large batches, with the same bytes.
// CPU and temporary files only.  Exit 77 where the temporary folder has no direct reads.
#include "strata/ngram/ple_reader.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ng = strata::ngram;
namespace fs = std::filesystem;

namespace {
int failures = 0;
void check(bool good, const std::string& what) {
    if (!good) ++failures;
    std::printf("%s: %s\n", good ? "ok" : "FAIL", what.c_str());
}
constexpr uint32_t kRows = 200000, kRow = 90;
constexpr uint64_t kHeader = 192;   // rows start off a page boundary, as in a GGUF

void expected(uint32_t row, uint8_t* out) {
    if (row >= kRows) { std::memset(out, 0, kRow); return; }
    for (uint32_t b = 0; b < kRow; ++b) out[b] = (uint8_t) ((row * 2654435761u + b * 97u) >> 7);
    std::memcpy(out, &row, 4);
}
void make_table(const fs::path& p, uint32_t rows = kRows, bool other = false) {
    std::ofstream f(p, std::ios::binary);
    f << std::string(kHeader, 'h');
    uint8_t r[kRow];
    for (uint32_t i = 0; i < rows; ++i) {
        expected(i, r);
        if (other) r[5] ^= 1;
        f.write((const char*) r, kRow);
    }
}
std::vector<uint32_t> random_rows(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint32_t> rows(n);
    for (uint32_t& x : rows) x = rng() % (kRows + kRows / 50);   // some lie past the table and read as zeros
    return rows;
}
bool right(ng::PleReader& rd, const std::vector<uint32_t>& rows) {
    std::vector<uint8_t> out(rows.size() * kRow, 0xCC);
    std::string err;
    if (!rd.collect(rd.issue(rows.data(), rows.size(), out.data()), err)) { std::printf("   collect: %s\n", err.c_str()); return false; }
    uint8_t want[kRow];
    for (size_t i = 0; i < rows.size(); ++i) {
        expected(rows[i], want);
        if (std::memcmp(want, &out[i * kRow], kRow) != 0) { std::printf("   row %u at %zu differs\n", rows[i], i); return false; }
    }
    return true;
}
/// Makes every read of the file fail from now on, although a reader has it open: a lock on Windows, a cut elsewhere.
struct Broken {
#if defined(_WIN32)
    HANDLE h = INVALID_HANDLE_VALUE;
    explicit Broken(const std::string& p) {
        h = CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
        OVERLAPPED o{};
        done = h != INVALID_HANDLE_VALUE && LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, MAXDWORD, MAXDWORD, &o);
    }
    ~Broken() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
#else
    explicit Broken(const std::string& p) { std::error_code ec; fs::resize_file(p, kHeader, ec); done = !ec; }
#endif
    bool done = false;
};
}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("ple_second_" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    const auto at = [&](const char* n) { return (dir / n).string(); };
    make_table(at("a.bin"));
    fs::copy_file(at("a.bin"), at("b.bin"));
    std::string err;
    const auto open = [&](ng::PleReader& rd, uint64_t cache = 0, bool io_thread = true) { return rd.open(at("a.bin"), kHeader, kRows, 32, cache, err, io_thread, kRow); };
    {
        ng::PleReader probe;
        if (!open(probe)) {
            std::printf("no direct reads here (%s): skipped\n", err.c_str());
            std::error_code ec;
            fs::remove_all(dir, ec);
            return 77;
        }
    }
    {
        ng::PleReader rd;
        check(open(rd) && rd.open_second(at("b.bin"), err), "a second copy opens");
        check(right(rd, random_rows(512, 1)), "the rows of the largest decode window, 32 tokens, are right");
        check(rd.snapshot().second_reads == 0, "and leave the second drive alone");
        for (const size_t n : {513, 520, 700}) check(right(rd, random_rows(n, (uint32_t) n)), "so are " + std::to_string(n) + " rows, about where the second drive joins in");
        for (uint32_t s = 2; s < 8; ++s) check(right(rd, random_rows(30000, s)), "a prompt's rows are right");
        const ng::ReaderStats st = rd.snapshot();
        check(st.second_reads > 0 && st.second_reads < st.reads, "both drives took part (" + std::to_string(st.second_reads) + " of " + std::to_string(st.reads) + " reads by the second)");
    }
    {
        ng::PleReader rd;
        check(open(rd, 1u << 20) && rd.open_second(at("b.bin"), err), "with a row cache");
        const auto rows = random_rows(30000, 9);
        check(right(rd, rows), "rows are right");
        const uint64_t reads = rd.snapshot().reads;
        check(rd.snapshot().second_reads > 0 && right(rd, rows) && rd.snapshot().reads == reads, "and rows from either drive are in the cache afterwards");
    }
    {
        ng::PleReader rd;
        check(open(rd, 1u << 12) && rd.open_second(at("b.bin"), err), "several clients");
        std::vector<char> good(4, 0);
        std::vector<std::thread> t;
        for (uint32_t c = 0; c < 4; ++c) t.emplace_back([&, c] { good[c] = right(rd, random_rows(c % 2 ? 16 : 20000, 20 + c)) && right(rd, random_rows(20000, 30 + c)); });
        for (auto& x : t) x.join();
        check(good == std::vector<char>(4, 1) && rd.snapshot().second_reads > 0, "each gets its own rows");
    }
    {
        ng::PleReader rd;
        const auto rows = random_rows(30000, 40);
        std::vector<uint8_t> out(rows.size() * kRow);
        check(open(rd) && rd.open_second(at("b.bin"), err), "closing with a batch on its way");
        (void) rd.issue(rows.data(), rows.size(), out.data());
        rd.close();
        check(!rd.is_open() && open(rd) && right(rd, rows) && rd.snapshot().second_reads == 0, "works, and a reader opened again has one drive");
    }
    {
        make_table(at("short.bin"), kRows - 1);
        make_table(at("other.bin"), kRows, true);
        fs::copy_file(at("a.bin"), at("tail.bin"));
        {   // as a copy that was broken off leaves it: the full size, and nothing in the last page
            std::fstream f(at("tail.bin"), std::ios::binary | std::ios::in | std::ios::out);
            const uint64_t size = fs::file_size(at("tail.bin")), last = (size - 1) / 4096 * 4096;
            f.seekp((std::streamoff) last);
            f << std::string((size_t) (size - last), '\0');
        }
        ng::PleReader rd, unthreaded;
        open(rd);
        const auto refused = [&](ng::PleReader& r, const std::string& p, const char* what) {
            err.clear();
            check(!r.open_second(p, err) && !err.empty(), std::string("refused, with a reason: ") + what);
        };
        refused(rd, at("missing.bin"), "no such file");
        refused(rd, at("short.bin"), "a file of another size");
        refused(rd, at("other.bin"), "a file with other bytes");
        refused(rd, at("tail.bin"), "a copy without its end");
        open(unthreaded, 0, false);
        refused(unthreaded, at("b.bin"), "a reader without a thread of its own");
        ng::PleReader closed;
        refused(closed, at("b.bin"), "a reader that is not open");
        check(right(rd, random_rows(30000, 50)) && rd.snapshot().second_reads == 0, "the reader then works on with one drive");
        check(rd.open_second(at("b.bin"), err), "and can still get a second one");
        refused(rd, at("b.bin"), "a third");
    }
    {
        fs::copy_file(at("a.bin"), at("c.bin"));
        ng::PleReader rd;
        check(open(rd) && rd.open_second(at("c.bin"), err), "a second drive that breaks down");
        {
            const Broken broken(at("c.bin"));
            check(broken.done, "its reads fail from now on");
            const auto rows = random_rows(30000, 60);
            std::vector<uint8_t> out(rows.size() * kRow);
            err.clear();
            check(!rd.collect(rd.issue(rows.data(), rows.size(), out.data()), err) && !err.empty(), "the batch fails with a reason, and does not hang");
            err.clear();
            check(!rd.collect(rd.issue(rows.data(), 16, out.data()), err) && !err.empty(), "and so does the next one");
        }
        check(open(rd) && right(rd, random_rows(30000, 61)), "opened again, the reader works");
    }
    {
        ng::PleReader rd;
        check(open(rd) && rd.open_second(at("b.bin"), err), "a first drive that breaks down");
        {
            const Broken broken(at("a.bin"));
            check(broken.done, "its reads fail from now on");
            const auto rows = random_rows(30000, 65);
            std::vector<uint8_t> out(rows.size() * kRow);
            err.clear();
            check(!rd.collect(rd.issue(rows.data(), rows.size(), out.data()), err) && !err.empty(), "the batch fails although the second drive works, and does not hang");
        }
#if !defined(_WIN32)
        make_table(at("a.bin"));   // it was cut, not locked
#endif
        check(open(rd) && right(rd, random_rows(30000, 66)), "opened again, the reader works");
    }
    {
        ng::PleReader rd;
        check(open(rd) && rd.open_second(at("b.bin"), err), "with the SSDs kept awake and reads delayed on purpose");
        rd.set_keepalive(1, 60);
        rd.set_injected_delay_us(200);
        check(right(rd, random_rows(3000, 70)) && rd.snapshot().second_reads == 0, "delayed reads all come from the first drive");
        rd.set_injected_delay_us(0);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        check(right(rd, random_rows(30000, 71)) && rd.snapshot().second_reads > 0, "and from both without the delay");
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("%s\n", failures ? "FAILED" : "OK");
    return failures ? 1 : 0;
}
