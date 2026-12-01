// RUN: %vernon-opt --vernon-lower-gpu-synchronization="spirv=true ballot-only-subgroups=true" --verify-diagnostics %s

func.func @shuffle(%value: f64, %lane: i32) -> f64 {
  // expected-error @+1 {{take i32 or f32 values}}
  %shuffled = "vernon.subgroup_shuffle"(%value, %lane) : (f64, i32) -> f64
  return %shuffled : f64
}
