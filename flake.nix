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
        rustToolchain = pkgs.rust-bin.stable."1.101.0".default.override {
          extensions = [
            "clippy"
            "rustfmt"
            "llvm-tools-preview"
          ];
        };
        # Backport nixpkgs#607195 while nixos-unstable still builds the
        # cargo-llvm-cov fixture against an incompatible Cargo layout.
        cargoLlvmCov = pkgs.cargo-llvm-cov.overrideAttrs (previous: {
          checkFlags = previous.checkFlags
            ++ pkgs.lib.optional (previous.version == "0.9.4") "--skip=issue520";
        });
        pythonLibraries = pkgs.lib.makeLibraryPath [
          pkgs.python315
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
          version = "1.9.2";

          src = pkgs.fetchzip {
            url = "https://github.com/chrchang/plink-ng/releases/download/v1.9.2/plink_linux_x86_64.zip";
            hash = "sha256-GbBK7kP0bCpteuKGSRouVQYXPiTWne6cY2Plw7jyvEs=";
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
          version = "2.0.0-b.1.6";

          src = pkgs.fetchzip {
            url = "https://github.com/chrchang/plink-ng/releases/download/v2.0.0-b.1.6/plink2_linux_amd_avx2.zip";
            hash = "sha256-R2cU0qumfmLD2ZVeRxH0tnYEqNH6gipjTWhoQuTyGBM=";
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

        makeRegenie = { executable, version, hash }: pkgs.stdenvNoCC.mkDerivation {
          pname = executable;
          inherit version;

          src = pkgs.fetchzip {
            url = "https://github.com/rgcgithub/regenie/releases/download/v${version}/regenie_v${version}.gz_x86_64_Linux.zip";
            inherit hash;
            stripRoot = false;
          };

          nativeBuildInputs = [ pkgs.patchelf ];
          buildInputs = [ pkgs.stdenv.cc.cc.lib ];
          dontUnpack = true;

          installPhase = ''
            runHook preInstall
            mkdir -p "$out/bin"
            install -m755 "$src/regenie_v${version}.gz_x86_64_Linux" "$out/bin/${executable}"
            patchelf \
              --set-interpreter "${pkgs.stdenv.cc.bintools.dynamicLinker}" \
              --set-rpath "${pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib ]}" \
              "$out/bin/${executable}"
            runHook postInstall
          '';
        };
      in {
        devShells.default = pkgs.mkShell {
          packages = with pkgs;
            [
              uv
              just
              ctx7
              time
              zstd
              zlib
              rustToolchain
              cargoLlvmCov
              pkg-config
              cacert
              openssl_4_1
              python315
              openjdk11_headless
              openblas
              lapack
              poppler-utils
              plink1Package
              plink2Package
              (makeRegenie {
                executable = "regenie";
                version = "4.1.3";
                hash = "sha256-pYxvmfWuKGUApnd/cAfx68RgDqurOr3Sr+6N3XGQ6Ns=";
              })
              # Reproduce the external reference in tests/parity/golden_metadata.json.
              (makeRegenie {
                executable = "regenie-4.1";
                version = "4.1";
                hash = "sha256-jsjwokhHqGWWcwMWOAWPluDhJkEkkyo4w4y1OsMZ3UI=";
              })
            ]
            ++ lib.optionals stdenv.hostPlatform.isLinux [ mold ];

          shellHook = ''
            export UV_PYTHON=${pkgs.python315}/bin/python3.15
            # Recipes that request --python 3.15 must also use the shell interpreter.
            export UV_PYTHON_PREFERENCE=only-system
            export PYO3_PYTHON="$UV_PYTHON"
            ${pkgs.lib.optionalString pkgs.stdenv.hostPlatform.isLinux ''
              export CPLUS_INCLUDE_PATH="${clangSystemHeaders}''${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
            ''}
            export CFLAGS="-D_DEFAULT_SOURCE ''${CFLAGS:+$CFLAGS}"
            export CXXFLAGS="-D_DEFAULT_SOURCE ''${CXXFLAGS:+$CXXFLAGS}"
            export JAVA_HOME=${pkgs.openjdk11_headless}
            export HAIL_JAVA_HOME=${pkgs.openjdk17_headless}
            export HAIL_BOOTSTRAP_PYTHON=${pkgs.python314}/bin/python3.14
            export HAIL_LD_LIBRARY_PATH=${pkgs.lib.makeLibraryPath [ pkgs.blas pkgs.lapack ]}
            export SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt
            export NIX_SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt
            # Keep nix-ld defaults scoped to foreign ELF loaders so they do not shadow Nix libraries.
            export LD_LIBRARY_PATH="${pythonLibraries}:/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            echo "GWAS Engine dev shell ready (uv, Rust, plink, plink2, regenie, Hail runtime tools)."
          '';
        };
      });
}
