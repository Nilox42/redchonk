// Compiles the GPU kernels (kernels/*.cpp) for gfx1100, the chip of both cards; src/hip.rs embeds them. Only clang from the ROCm folder is
// needed: the kernels use no HIP or C++ headers.
use std::path::PathBuf;
use std::process::Command;

const KERNELS: [&str; 2] = ["nemochonk", "drafter"];

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-env-changed=REDCHONK_ROCM");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels");
    // REDCHONK_ROCM, else `rocm` in the repository (setup.sh puts it there) or beside it, else /opt/rocm
    let rocm = std::env::var("REDCHONK_ROCM").map(PathBuf::from).unwrap_or_else(|_| [root.join("rocm"), root.join("../rocm")].into_iter().find(|p| p.exists()).unwrap_or("/opt/rocm".into()));
    let find = |what: &str, places: [&str; 4]| places.iter().map(|p| rocm.join(p)).find(|p| p.exists()).unwrap_or_else(|| panic!("{what} not found under {} (set REDCHONK_ROCM to the ROCm folder)", rocm.display()));
    let clang = find("clang++", ["lib/llvm/bin/clang++", "llvm/bin/clang++", "bin/clang++", "clang++"]);
    let bitcode = find("amdgcn bitcode", ["lib/llvm/amdgcn/bitcode", "lib/llvm/lib/amdgcn/bitcode", "llvm/lib/amdgcn/bitcode", "amdgcn/bitcode"]);
    std::thread::scope(|s| for name in KERNELS {
        let (root, out, rocm, clang, bitcode) = (&root, &out, &rocm, &clang, &bitcode);
        s.spawn(move || {
            let src = root.join("kernels").join(format!("{name}.cpp"));
            let st = Command::new(clang)
                .args(["-c", "-x", "hip", "--offload-device-only", "--no-gpu-bundle-output", "--offload-arch=gfx1100"])
                .args(["-nogpuinc", "-nostdinc", "-O3", "-std=c++20", "-ffp-contract=fast", "-fno-math-errno"])
                .args(["-mno-wavefrontsize64", "-Wall", "-Wno-unused-function", "-Wno-deprecated-enum-float-conversion"])
                .arg(format!("--rocm-path={}", rocm.display())).arg(format!("--rocm-device-lib-path={}", bitcode.display()))
                .arg("-o").arg(out.join(format!("{name}.co"))).arg(&src)
                .status().expect("could not start clang++");
            if !st.success() { panic!("kernel compile failed: {}", src.display()); }
        });
    });
}
