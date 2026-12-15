# Formatting: `nix fmt` locally and the `formatting` check in `nix flake check`.
{inputs, ...}: {
  imports = [inputs.treefmt-nix.flakeModule];
  perSystem = {config, ...}: {
    treefmt = {
      projectRootFile = "flake.nix";
      programs.rustfmt = {
        enable = true;
        package = config.rust.nightly;
      };
      programs.alejandra.enable = true;
    };
  };
}
