#pragma once

namespace hymt {

class GgufFile;
enum class LoadError { None, Io, CorruptModel, Unsupported, OutOfMemory };

}  // namespace hymt
