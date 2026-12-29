{
  description = "GWAS Engine (g) development environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, flake-utils, rust-overlay }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
          overlays = [ (import rust-overlay) ];
        };
        rustToolchain = pkgs.rust-bin.stable."1.97.1".default.override {
          extensions = [
            "clippy"
            "rustfmt"
          ];
        };
        pythonLibraries = pkgs.lib.makeLibraryPath [
          pkgs.python314
          pkgs.stdenv.cc.cc.lib
          pkgs.zlib
        ];
        # The pinned clang-tidy wheel runs outside the Nix compiler wrapper.
        cxxHeaders = "${pkgs.stdenv.cc.cc}/include/c++/${pkgs.stdenv.cc.cc.version}";
        clangSystemHeaders = pkgs.lib.concatStringsSep ":" [
          cxxHeaders
          "${cxxHeaders}/${pkgs.stdenv.hostPlatform.config}"
          "${cxxHeaders}/backward"
          "${pkgs.stdenv.cc.libc.dev}/include"
        ];
        plink1Package = pkgs.stdenvNoCC.mkDerivation {
          pname = "plink";
          version = "1.90b7.11";

          src = pkgs.fetchzip {
            url = "https://s3.amazonaws.com/plink1-assets/plink_linux_x86_64_20250819.zip";
            hash = "sha256-NSjHOUMPFrhiv33UGQ1+z/9AeTYRbs7YgUCLd+Y07qA=";
            stripRoot = false;
          };

          installPhase = ''
            runHook preInstall
            mkdir -p "$out/bin" "$out/share/doc/plink"
            install -m755 plink "$out/bin/plink"
            if [ -f LICENSE ]; then
              install -m644 LICENSE "$out/share/doc/plink/"
            fi
            runHook postInstall
          '';
        };

        plink2Package = pkgs.stdenvNoCC.mkDerivation {
          pname = "plink2";
          version = "2.0.0-a.6.33";

          src = pkgs.fetchzip {
            url = "https://s3.amazonaws.com/plink2-assets/alpha6/plink2_linux_amd_avx2_20260228.zip";
            hash = "sha256-VEu1NJ1mTel3wKRZgnm0dCHylN5vjbw0x9hPRbTpaXQ=";
            stripRoot = false;
          };

          installPhase = ''
            runHook preInstall
            mkdir -p "$out/bin" "$out/share/doc/plink2"
            install -m755 plink2 "$out/bin/plink2"
            install -m755 vcf_subset "$out/bin/vcf_subset"
            if [ -f intel-simplified-software-license.txt ]; then
              install -m644 intel-simplified-software-license.txt "$out/share/doc/plink2/"
            fi
            runHook postInstall
          '';
        };

        regeniePackage = pkgs.stdenvNoCC.mkDerivation {
          pname = "regenie";
          version = "4.1";

          src = pkgs.fetchzip {
            url = "https://github.com/rgcgithub/regenie/releases/download/v4.1/regenie_v4.1.gz_x86_64_Linux.zip";
            hash = "sha256-jsjwokhHqGWWcwMWOAWPluDhJkEkkyo4w4y1OsMZ3UI=";
            stripRoot = false;
          };

          nativeBuildInputs = [ pkgs.patchelf ];
          buildInputs = [ pkgs.stdenv.cc.cc.lib ];
          dontUnpack = true;

          installPhase = ''
            runHook preInstall
            mkdir -p "$out/bin"
            install -m755 "$src/regenie_v4.1.gz_x86_64_Linux" "$out/bin/regenie"
            patchelf \
              --set-interpreter "${pkgs.stdenv.cc.bintools.dynamicLinker}" \
              --set-rpath "${pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib ]}" \
              "$out/bin/regenie"
            runHook postInstall
          '';
        };
      in {
        devShells.default = pkgs.mkShell {
          packages = with pkgs;
            [
              uv
              just
              time
              zstd
              zlib
              rustToolchain
              cargo-llvm-cov
              pkg-config
              cacert
              openssl
              python314
              openjdk11_headless
              openblas
              lapack
              poppler-utils
              plink1Package
              plink2Package
              regeniePackage
            ]
            ++ lib.optionals stdenv.isLinux [ mold ];

          shellHook = ''
            export UV_PYTHON=${pkgs.python314}/bin/python3.14
            # Recipes that request --python 3.14 must also use the shell interpreter.
            export UV_PYTHON_PREFERENCE=only-system
            export PYO3_PYTHON="$UV_PYTHON"
            ${pkgs.lib.optionalString pkgs.stdenv.isLinux ''
              export CPLUS_INCLUDE_PATH="${clangSystemHeaders}''${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
            ''}
            export CFLAGS="-D_DEFAULT_SOURCE ''${CFLAGS:+$CFLAGS}"
            export CXXFLAGS="-D_DEFAULT_SOURCE ''${CXXFLAGS:+$CXXFLAGS}"
            export JAVA_HOME=${pkgs.openjdk11_headless}
            export SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt
            export NIX_SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt
            export LD_LIBRARY_PATH="${pythonLibraries}:/run/opengl-driver/lib''${NIX_LD_LIBRARY_PATH:+:$NIX_LD_LIBRARY_PATH}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            echo "GWAS Engine dev shell ready (uv, Rust, plink, plink2, regenie, Hail runtime tools)."
          '';
        };
      });
}
