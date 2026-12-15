# Dependencies under watch: cargo-deny (licences, bans, sources) and
# cargo-audit (RustSec advisories from the pinned flake input), offline.
{inputs, ...}: {
  perSystem = {config, ...}: let
    inherit (config.rust) craneLib;
    src = config.ohm.src [(config.ohm.keep.named "deny.toml")];
  in {
    checks = {
      ohm-deny = craneLib.cargoDeny {
        inherit src;
        cargoDenyChecks = "bans licenses sources";
        meta.description = "cargo-deny: licences, bans, sources";
      };
      ohm-audit = craneLib.cargoAudit {
        inherit src;
        inherit (inputs) advisory-db;
        meta.description = "cargo-audit: RustSec advisories, offline";
      };
    };
  };
}
