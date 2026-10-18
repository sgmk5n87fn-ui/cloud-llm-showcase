#!/bin/sh
# Builds "Cloud LLM.app" (app/build/) from the Swift package, with the VM agent and the recipes as resources.
# The CLI goes into the bundle too: "Cloud LLM.app/Contents/MacOS/cloudllm".
set -eu
cd "$(dirname "$0")/.."

swift build -c release --product CloudLLMApp
swift build -c release --product cloudllm
BIN="$(swift build -c release --show-bin-path)"

APP="build/Cloud LLM.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/agent" "$APP/Contents/Resources/recipes"
cp "$BIN/CloudLLMApp" "$APP/Contents/MacOS/CloudLLMApp"
cp "$BIN/cloudllm" "$APP/Contents/MacOS/cloudllm"
cp ../agent/cloudllm_agent.py "$APP/Contents/Resources/agent/"
cp ../recipes/*.json "$APP/Contents/Resources/recipes/"

cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>CloudLLMApp</string>
  <key>CFBundleIdentifier</key><string>local.cloudllm.app</string>
  <key>CFBundleName</key><string>Cloud LLM</string>
  <key>CFBundleDisplayName</key><string>Cloud LLM</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST

codesign --force --sign - "$APP" >/dev/null 2>&1 || true
echo "built $(pwd)/$APP"
