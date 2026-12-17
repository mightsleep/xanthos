# Miri over xanthos's unsafe paths (`DstBuf`, `SpanBuf`, `tables.rs`, 64-bit SWAR
# `portable.rs`, and the AVX2 backend + compress-free Hangul kernels). Runs as
# an app outside the sandbox because `cargo miri setup` builds a sysroot.
{lib, ...}: {
  perSystem = {
    config,
    pkgs,
    system,
    ...
  }: let
    cells =
      [
        {
          name = "portable";
          flags = "";
        }
      ]
      ++ lib.optional (lib.hasPrefix "x86_64" system) {
        name = "avx2";
        flags = "-C target-feature=+avx2,+bmi2,+popcnt";
      };

    launchLines =
      cells
      |> map (c: ''start ${c.name} ${lib.escapeShellArg c.flags}'')
      |> lib.concatLines;
  in {
    apps.miri = {
      type = "app";
      meta.description = "Run Miri (-Zmiri-strict-provenance) across portable and AVX2 tiers";
      program = lib.getExe (pkgs.writeShellApplication {
        name = "xanthos-miri";
        runtimeInputs = [config.rust.miri pkgs.stdenv.cc];
        text = ''
          export MIRIFLAGS="''${MIRIFLAGS:--Zmiri-strict-provenance}"
          cargo miri setup
          logs=$(mktemp -d)
          trap 'rm -rf "$logs"' EXIT
          cells=()
          start() {
            cells+=("$1")
            RUSTFLAGS="$2" cargo miri test --test miri --target-dir "target/miri-$1" \
              >"$logs/$1" 2>&1 &
          }
          ${launchLines}
          failed=0
          for _ in "''${cells[@]}"; do
            wait -n || failed=1
          done
          for cell in "''${cells[@]}"; do
            echo "== miri: $cell"
            cat "$logs/$cell"
          done
          exit "$failed"
        '';
      });
    };
  };
}
