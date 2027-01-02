#pragma once
// gguf_loader.hpp — Fast zero-dependency GGUF v2/v3 reader for Strata-Basalt CPU engine.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt {

enum GgmlType : uint32_t {
    GGML_TYPE_F32  = 0,
    GGML_TYPE_F16  = 1,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q2_K = 10,
    GGML_TYPE_Q4_K = 12,
};

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims; // GGUF ne[0..nd-1], ne[0] is contiguous inner dim
    uint32_t type = 0;
    uint64_t rel_offset = 0;
    uint64_t abs_offset = 0;
    uint64_t byte_size = 0;
};

struct GgufFile {
    std::string path;
    uint32_t version = 0;
    uint64_t alignment = 32;
    uint64_t data_start = 0;
    uint64_t file_size = 0;

    std::unordered_map<std::string, std::string> kv_str;
    std::unordered_map<std::string, int64_t> kv_int;
    std::unordered_map<std::string, double> kv_flt;
    std::unordered_map<std::string, std::vector<int64_t>> kv_arr_int;
    std::unordered_map<std::string, std::vector<std::string>> kv_arr_str;

    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, size_t> tensor_map;

    static std::string read_str(FILE* f) {
        uint64_t len = 0;
        if (std::fread(&len, 8, 1, f) != 1) throw std::runtime_error("Unexpected EOF reading string length");
        std::string s(len, '\0');
        if (len > 0 && std::fread(s.data(), 1, len, f) != len) {
            throw std::runtime_error("Unexpected EOF reading string payload");
        }
        return s;
    }

    template <typename T>
    static T read_pod(FILE* f) {
        T val{};
        if (std::fread(&val, sizeof(T), 1, f) != 1) throw std::runtime_error("Unexpected EOF reading POD");
        return val;
    }

    void parse_header(const std::string& filepath) {
        path = filepath;
        FILE* f = std::fopen(filepath.c_str(), "rb");
        if (!f) throw std::runtime_error("Cannot open GGUF file: " + filepath);

#ifdef _WIN32
        _fseeki64(f, 0, SEEK_END);
        file_size = (uint64_t)_ftelli64(f);
        _fseeki64(f, 0, SEEK_SET);
#else
        fseeko(f, 0, SEEK_END);
        file_size = (uint64_t)ftello(f);
        fseeko(f, 0, SEEK_SET);
#endif
        // Use 4 MB read buffer for fast metadata parsing
        std::vector<char> io_buf(4 * 1024 * 1024);
        std::setvbuf(f, io_buf.data(), _IOFBF, io_buf.size());

        char magic[4];
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "GGUF", 4) != 0) {
            std::fclose(f);
            throw std::runtime_error("Invalid GGUF magic");
        }
        version = read_pod<uint32_t>(f);
        uint64_t n_tensors = read_pod<uint64_t>(f);
        uint64_t n_kv = read_pod<uint64_t>(f);

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = read_str(f);
            uint32_t vt = read_pod<uint32_t>(f);
            read_kv_value(f, key, vt);
        }
        auto it_al = kv_int.find("general.alignment");
        if (it_al != kv_int.end() && it_al->second > 0) alignment = (uint64_t)it_al->second;

        tensors.resize((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo ti;
            ti.name = read_str(f);
            uint32_t nd = read_pod<uint32_t>(f);
            ti.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) ti.dims[d] = read_pod<uint64_t>(f);
            ti.type = read_pod<uint32_t>(f);
            ti.rel_offset = read_pod<uint64_t>(f);
            tensors[(size_t)i] = std::move(ti);
        }

#ifdef _WIN32
        uint64_t header_end = (uint64_t)_ftelli64(f);
#else
        uint64_t header_end = (uint64_t)ftello(f);
#endif
        std::fclose(f);

        data_start = ((header_end + alignment - 1) / alignment) * alignment;

        // Compute exact byte sizes by sorting offsets
        std::vector<size_t> order(tensors.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        for (size_t i = 0; i < tensors.size(); ++i) {
            tensors[i].abs_offset = data_start + tensors[i].rel_offset;
            tensor_map[tensors[i].name] = i;
        }
        // Sort index order by abs_offset
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return tensors[a].abs_offset < tensors[b].abs_offset;
        });
        for (size_t idx = 0; idx < order.size(); ++idx) {
            size_t cur = order[idx];
            uint64_t next_abs = (idx + 1 < order.size()) ? tensors[order[idx + 1]].abs_offset : file_size;
            tensors[cur].byte_size = (next_abs >= tensors[cur].abs_offset) ? (next_abs - tensors[cur].abs_offset) : 0;
        }
    }

    const TensorInfo& get_tensor(const std::string& name) const {
        auto it = tensor_map.find(name);
        if (it == tensor_map.end()) throw std::runtime_error("Missing GGUF tensor: " + name);
        return tensors[it->second];
    }

    bool has_tensor(const std::string& name) const {
        return tensor_map.find(name) != tensor_map.end();
    }

    int64_t get_int(const std::string& key, int64_t def = 0) const {
        auto it = kv_int.find(key);
        return (it != kv_int.end()) ? it->second : def;
    }

    double get_float(const std::string& key, double def = 0.0) const {
        auto it = kv_flt.find(key);
        if (it != kv_flt.end()) return it->second;
        auto iti = kv_int.find(key);
        return (iti != kv_int.end()) ? (double)iti->second : def;
    }

    std::string get_str(const std::string& key, const std::string& def = "") const {
        auto it = kv_str.find(key);
        return (it != kv_str.end()) ? it->second : def;
    }

private:
    int64_t read_int_by_type(FILE* f, uint32_t vt) {
        switch (vt) {
            case 0: return (int64_t)read_pod<uint8_t>(f);
            case 1: return (int64_t)read_pod<int8_t>(f);
            case 2: return (int64_t)read_pod<uint16_t>(f);
            case 3: return (int64_t)read_pod<int16_t>(f);
            case 4: return (int64_t)read_pod<uint32_t>(f);
            case 5: return (int64_t)read_pod<int32_t>(f);
            case 7: return (int64_t)(read_pod<uint8_t>(f) != 0);
            case 10: return (int64_t)read_pod<uint64_t>(f);
            case 11: return (int64_t)read_pod<int64_t>(f);
            default: throw std::runtime_error("Not an integer GGUF KV type");
        }
    }

    void skip_scalar(FILE* f, uint32_t vt) {
        static const size_t sz_tbl[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (vt < 13 && sz_tbl[vt] > 0) {
            char buf[8];
            if (std::fread(buf, 1, sz_tbl[vt], f) != sz_tbl[vt]) throw std::runtime_error("EOF skipping scalar");
        } else if (vt == 8) {
            (void)read_str(f);
        } else if (vt == 9) {
            uint32_t et = read_pod<uint32_t>(f);
            uint64_t cnt = read_pod<uint64_t>(f);
            for (uint64_t j = 0; j < cnt; ++j) skip_scalar(f, et);
        }
    }

    void read_kv_value(FILE* f, const std::string& key, uint32_t vt) {
        if (vt == 6) {
            kv_flt[key] = (double)read_pod<float>(f);
        } else if (vt == 12) {
            kv_flt[key] = read_pod<double>(f);
        } else if (vt == 8) {
            kv_str[key] = read_str(f);
        } else if (vt == 9) {
            uint32_t et = read_pod<uint32_t>(f);
            uint64_t cnt = read_pod<uint64_t>(f);
            if (et == 8) {
                std::vector<std::string> arr;
                arr.reserve((size_t)cnt);
                for (uint64_t j = 0; j < cnt; ++j) arr.push_back(read_str(f));
                kv_arr_str[key] = std::move(arr);
            } else if (et != 6 && et != 12 && et != 9) {
                std::vector<int64_t> arr;
                arr.reserve((size_t)cnt);
                for (uint64_t j = 0; j < cnt; ++j) arr.push_back(read_int_by_type(f, et));
                kv_arr_int[key] = std::move(arr);
            } else {
                for (uint64_t j = 0; j < cnt; ++j) skip_scalar(f, et);
            }
        } else {
            kv_int[key] = read_int_by_type(f, vt);
        }
    }
};

} // namespace basalt
