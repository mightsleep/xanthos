# Dev shell: fenix nightly (with aarch64 std for cross-checks), nextest,
# cargo-deny, cargo-audit, and pinned Unicode 18.0 NormalizationTest.txt.
{
  perSystem = {
    config,
    pkgs,
    ...
  }: {
    devShells.default = pkgs.mkShell {
      buildInputs = with pkgs; [
        config.rust.nightlyDev
        cargo-nextest
        cargo-deny
        cargo-audit
      ];
      XANTHOS_NORMALIZATION_TEST = config.xanthos.normalizationTest;
      shellHook = ''
        echo "xanthos dev shell, $(rustc --version)"
        echo "aarch64 std present: cargo check --target aarch64-unknown-linux-gnu --lib --no-default-features"
      '';
    };
  };
}
