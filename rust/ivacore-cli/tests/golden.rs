//! The shared test data in `tests/golden`: the command gives the expected output files.
#[path = "../../ivacore-core/tests/support/golden.rs"]
mod golden;

use std::process::Command;

#[test]
fn command_gives_the_expected_files() {
    let out = std::env::temp_dir().join(format!("ivacore-golden-{}", std::process::id()));
    let mut worst = 0.0f64;
    for c in golden::cases() {
        let case_dir = out.join(&c.name);
        std::fs::create_dir_all(&case_dir).unwrap();
        let prefix = case_dir.join("y");
        let o = Command::new(env!("CARGO_BIN_EXE_ivacore"))
            .arg(golden::dir().join(&c.input))
            .arg(&prefix)
            .args(&c.args)
            .output()
            .unwrap();
        assert!(o.status.success(), "{}: {}", c.name, String::from_utf8_lossy(&o.stderr));
        let err = golden::rel_error(
            &golden::read_outputs(&prefix),
            &golden::read_outputs(&golden::dir().join(&c.expected)),
        );
        assert!(err <= c.tol, "{}: {err:.3e} > {}", c.name, c.tol);
        worst = worst.max(err);
    }
    std::fs::remove_dir_all(&out).ok();
    golden::record("golden/cli", worst);
}
