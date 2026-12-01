#include "compiler_internal.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "llvm/Support/raw_ostream.h"

namespace vernon::compiler {

// A diagnostic reads `file:line:column: severity: message`, as the frontend's own do. An operation inlined or fused
// from others reports the first source position its location holds.
void appendDiagnostic(std::string &output, mlir::Diagnostic &diagnostic) {
    llvm::raw_string_ostream stream(output);
    if (!output.empty())
        stream << '\n';
    if (auto position = diagnostic.getLocation()->findInstanceOf<mlir::FileLineColRange>())
        stream << position.getFilename().getValue() << ':' << position.getStartLine() << ':'
               << position.getStartColumn();
    else
        stream << diagnostic.getLocation();
    switch (diagnostic.getSeverity()) {
    case mlir::DiagnosticSeverity::Error:
        stream << ": error: ";
        break;
    case mlir::DiagnosticSeverity::Warning:
        stream << ": warning: ";
        break;
    case mlir::DiagnosticSeverity::Note:
        stream << ": note: ";
        break;
    case mlir::DiagnosticSeverity::Remark:
        stream << ": remark: ";
        break;
    }
    stream << diagnostic;
}

} // namespace vernon::compiler
