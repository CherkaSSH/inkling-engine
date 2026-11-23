{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  packages = with pkgs; [ cmake ninja gcc pkg-config shaderc glslang vulkan-headers vulkan-loader vulkan-tools spirv-headers
    httplib nlohmann_json python3 ];
  shellHook = ''
    export VK_ICD_FILENAMES=/run/opengl-driver/share/vulkan/icd.d/intel_icd.x86_64.json
  '';
}
