# Dependencies under watch: cargo-deny (licences, bans, sources) and
# cargo-audit (RustSec advisories from the pinned flake input), offline.
{inputs, ...}: {
  perSystem = {config, ...}: let
    inherit (config.rust) craneLib;
    src = config.xanthos.src [(config.xanthos.keep.named "deny.toml")];
  in {
    checks = {
      xanthos-deny = craneLib.cargoDeny {
        inherit src;
        cargoDenyChecks = "bans licenses sources";
        meta.description = "cargo-deny: licences, bans, sources";
      };
      xanthos-audit = craneLib.cargoAudit {
        inherit src;
        inherit (inputs) advisory-db;
        meta.description = "cargo-audit: RustSec advisories, offline";
      };
    };
  };
}
