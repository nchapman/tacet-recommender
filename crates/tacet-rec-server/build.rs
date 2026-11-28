use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let web_dist = manifest_dir.join("../../web/dist");
    println!("cargo:rerun-if-changed={}", web_dist.display());

    if web_dist.join("index.html").exists() {
        println!("cargo:rustc-env=TACET_WEB_DIST={}", web_dist.display());
    } else {
        let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("empty_web_dist");
        let _ = std::fs::create_dir_all(&out_dir);
        let _ = std::fs::write(
            out_dir.join("index.html"),
            "<!doctype html><html><body style='background:#09090b;color:#fff;font-family:sans-serif;padding:2rem'><h2>Tacet UI not built</h2><p>Run <code>cd web &amp;&amp; npm install &amp;&amp; npm run build</code> then rebuild <code>tacet-rec-server</code>.</p></body></html>",
        );
        println!("cargo:rustc-env=TACET_WEB_DIST={}", out_dir.display());
    }
}
