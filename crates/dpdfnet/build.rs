//! Link Apple's `clang_rt.osx` compiler runtime on macOS so statically linked `ort-sys`
//! CoreML availability checks (`___isPlatformVersionAtLeast`) resolve under fat LTO.

fn main() {
	println!("cargo:rerun-if-changed=build.rs");
	if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
		return;
	}
	if let Ok(output) = std::process::Command::new("clang")
		.arg("--print-resource-dir")
		.output()
		&& output.status.success()
	{
		let resource_dir = String::from_utf8_lossy(&output.stdout).trim().to_owned();
		let darwin_lib_dir = std::path::PathBuf::from(resource_dir)
			.join("lib")
			.join("darwin");
		if darwin_lib_dir.join("libclang_rt.osx.a").is_file() {
			println!(
				"cargo:rustc-link-search=native={}",
				darwin_lib_dir.display()
			);
			println!("cargo:rustc-link-lib=static=clang_rt.osx");
		}
	}
}
