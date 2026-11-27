// Runs the compiler C API fuzz target over inputs without libFuzzer, so every build exercises it: a `.mlir` file
// contributes the seeds of each of its `// -----` modules, and any other file is one fuzz input. `--write DIR` also
// writes every input run into DIR, as a libFuzzer seed corpus.

#include "compiler_c_api_fuzz.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>

namespace {

std::string read(const std::filesystem::path &path) {
    std::ifstream stream(path, std::ios::binary);
    std::ostringstream contents;
    contents << stream.rdbuf();
    return contents.str();
}

std::vector<std::string> modules(const std::string &text) {
    std::vector<std::string> result;
    std::istringstream lines(text);
    std::string current;
    for (std::string line; std::getline(lines, line);) {
        if (line.rfind("// -----", 0) == 0) {
            result.push_back(std::move(current));
            current.clear();
        } else {
            current += line + "\n";
        }
    }
    result.push_back(std::move(current));
    return result;
}

} // namespace

int main(int argc, char **argv) {
    std::filesystem::path output;
    std::vector<std::filesystem::path> files;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--write" && index + 1 < argc) {
            output = argv[++index];
            std::filesystem::create_directories(output);
        } else if (std::filesystem::is_directory(argument)) {
            for (const auto &entry : std::filesystem::recursive_directory_iterator(argument))
                if (entry.is_regular_file())
                    files.push_back(entry.path());
        } else {
            files.emplace_back(argument);
        }
    }
    std::sort(files.begin(), files.end());
    size_t count = 0;
    auto runInput = [&](const std::string &input) {
        LLVMFuzzerTestOneInput(reinterpret_cast<const uint8_t *>(input.data()), input.size());
        if (!output.empty()) {
            std::ofstream(output / std::to_string(std::hash<std::string>{}(input)), std::ios::binary) << input;
        }
        ++count;
    };
    for (const std::filesystem::path &file : files) {
        const std::string contents = read(file);
        if (file.extension() != ".mlir") {
            runInput(contents);
            continue;
        }
        for (const std::string &module : modules(contents))
            for (const std::string &seed : vernon::fuzz::compilerCApiSeeds(module))
                runInput(seed);
    }
    std::printf("ran %zu inputs from %zu files\n", count, files.size());
    return count == 0 ? 1 : 0;
}
