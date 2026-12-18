{
  description = "QEngine (V-Sekai fork): CUDA inference engine. The nix devshell is the canonical build path on this workspace (no Docker / pixi / host-CUDA build).";

  # Pinned to a nixos-unstable rev that carries CUDA 13.1 and gcc15 — QEngine's intended toolchain
  # (CMakeLists top comment: "nvcc 13.1 rejects the system GCC 16; GCC 15 works"). The host's own
  # gcc is 16 (too new for nvcc), so the shell supplies nvcc 13.1 + gcc15 itself.
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/23bf3288d87fd6d46b0f2ef6e7050b770839f5d6";
  };

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true; # NVIDIA CUDA toolkit components
      };

      cuda = pkgs.cudaPackages_13_1.cudatoolkit; # nvcc 13.1

      # Converter + its no-GPU known-answer tests (tools/qformats/*.py, tests/*_unit.py).
      python = pkgs.python3.withPackages (ps: [ ps.numpy ]);

      # Default SASS target. sm_86 runs on both cards of this host (RTX 3090 + RTX 4090); one CUDA
      # arch per build (CMake refuses a list for a single object). Override with
      # -DCMAKE_CUDA_ARCHITECTURES=89 for a 4090-only build.
      cudaArch = "86";

      # gcc15Stdenv: nvcc 13.1's supported host compiler is gcc <= 15, and the host's own gcc is 16
      # (too new), so the shell must supply gcc15 rather than fall through to /usr/bin/g++.
      shell = (pkgs.mkShell.override { stdenv = pkgs.gcc15Stdenv; }) {
        packages = [
          pkgs.cmake # >= 3.24 (QEngine requires 3.24)
          pkgs.ninja
          pkgs.pkg-config
          pkgs.git
          pkgs.curl
          cuda # nvcc 13.1, cudart, cuda_driver stub, cublas (qglm)
          python # python3 + numpy, for the converter and its ctest
        ];

        # A narrow symlink dir exposing ONLY the NVIDIA driver's userspace libs (libcuda etc.) so
        # store-built binaries and the driver-linking tests (d8_unit, vmm_range_unit) find them at
        # runtime. Fedora keeps these in /usr/lib64; we must NOT put all of /usr/lib64 on
        # LD_LIBRARY_PATH (its glibc would shadow nix's and break every nix binary). NixOS resolves
        # this via /run/opengl-driver/lib, which does not exist here.
        shellHook = ''
          export CC=${pkgs.gcc15}/bin/gcc
          export CXX=${pkgs.gcc15}/bin/g++
          export CUDA_PATH=${cuda}
          export CUDAARCHS=${cudaArch}

          _qe_drv="''${XDG_CACHE_HOME:-$HOME/.cache}/qengine/driver-libs"
          mkdir -p "$_qe_drv"
          for _l in libcuda.so.1 libnvidia-ptxjitcompiler.so.1 libnvidia-ml.so.1; do
            if [ -e "/usr/lib64/$_l" ]; then ln -sf "/usr/lib64/$_l" "$_qe_drv/$_l"; fi
          done
          export LD_LIBRARY_PATH="$_qe_drv:${cuda}/lib:''${LD_LIBRARY_PATH:-}"

          echo "QEngine nix devshell  (CUDA ${cuda.version}, gcc15, sm_${cudaArch})"
          echo "  configure:  nix develop -c cmake -B \"\$HOME/qengine-build\" -S \"\$PWD\" -G Ninja \\"
          echo "                -DCMAKE_CUDA_ARCHITECTURES=${cudaArch} \\"
          echo "                -DCMAKE_CXX_COMPILER=\"\$CXX\" -DCMAKE_CUDA_HOST_COMPILER=\"\$CXX\""
          echo "  build:      nix develop -c cmake --build \"\$HOME/qengine-build\""
          echo "  test:       nix develop -c ctest --test-dir \"\$HOME/qengine-build\" --output-on-failure"
          echo "  (build dir is kept under \$HOME, not /mnt/fire: that pool is caseinsensitive)"
        '';
      };
      # The engine, built the way the devshell builds it: nvcc 13.1 with gcc15, SASS for the cards
      # this workspace has. CMake refuses a list for a single object, so one arch per build.
      # gcc15 is what nvcc 13.1 accepts as its host compiler, and the host's own gcc is newer than
      # that. The devshell exports these; a derivation sets them the same way.
      qengine = pkgs.stdenv.mkDerivation {
        pname = "qengine";
        version = builtins.readFile ./VERSION;
        src = ./.;
        nativeBuildInputs = [ pkgs.cmake pkgs.ninja pkgs.git pkgs.curl cuda ];
        CC = "${pkgs.gcc15}/bin/gcc";
        CXX = "${pkgs.gcc15}/bin/g++";
        cmakeFlags = [
          "-DCMAKE_BUILD_TYPE=Release"
          "-DCMAKE_CUDA_ARCHITECTURES=${cudaArch}"
          "-DCMAKE_CUDA_COMPILER=${cuda}/bin/nvcc"
        ];
        installPhase = ''
          runHook preInstall
          mkdir -p $out/lib $out/bin $out/app
          cp -r build/libqengine.so build/libqflash.so build/libqflash_q35.so build/flash_run $out/bin/ 2>/dev/null || true
          cp -r server $out/app/
          cp -r data $out/app/ 2>/dev/null || true
          cp -r requirements.txt $out/app/ 2>/dev/null || true
          runHook postInstall
        '';
      };

      # The weights inside the image, not mounted: 43 GB of int4 experts. Point this at the bf16
      # copy (Qwen4-35B-A3B-ja-clean, 106 GB) for the unquantised model.
      modelDir = "/home/setup/models/Qwen4-35B-A3B-QEngine-base";

      # The weights are a derivation input, not a path read inside the build: nix's builder sees only
      # its declared inputs, so naming /home/setup/models there fails with the directory simply absent.
      # Assigning the path to src is what makes nix copy it into the store and expose it as $src.
      qwen4Model = pkgs.stdenv.mkDerivation {
        pname = "qwen4-35b-a3b-qengine";
        version = "0.1";
        src = modelDir;
        dontUnpack = true;
        buildPhase = "true";
        installPhase = ''
          runHook preInstall
          mkdir -p $out/models
          cp -rL --no-preserve=mode $src $out/models/Qwen4-35B-A3B-QEngine-base
          chmod -R u+w $out
          runHook postInstall
        '';
      };

      pythonEnv = pkgs.python3.withPackages (ps: [ ps.numpy ps.fastapi ps.uvicorn ]);

    in
    {
      devShells.${system}.default = shell;

      # `nix build .#qwen4Image` writes a tarball for `docker load` or `podman load`. The image is
      # tens of gigabytes because the model is in it; that is what "baked in" means here, and it is
      # the opposite of the base Dockerfile's convention of mounting the model.
      packages.${system}.qwen4Image = pkgs.dockerTools.buildLayeredImage {
        name = "qengine-qwen4";
        tag = "0.1";
        contents = [ qengine qwen4Model pythonEnv pkgs.busybox ];
        config = {
          Cmd = [
            "${pythonEnv}/bin/python"
            "/bin/qengine/app/server/app.py"
            "--port"
            "8100"
          ];
          Env = [
            "QE_MODEL=/bin/qwen4-35b-a3b-qengine/models/Qwen4-35B-A3B-QEngine-base"
            "LD_LIBRARY_PATH=/bin/qengine/lib"
            "PYTHONPATH=/bin/qengine/app"
          ];
          ExposedPorts = { "8100/tcp" = { }; };
          WorkingDir = "/bin/qengine/app";
        };
      };
    };
}
