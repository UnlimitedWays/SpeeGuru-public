#!/bin/bash
# Create the local code-signing identity SpeeGuru builds are signed with.
#
# Why: an ad-hoc signature identifies the app to macOS by its code hash, which
# changes with every build. Screen Recording, Microphone and Accessibility are
# granted to that hash, so each rebuild silently voided them while System
# Settings went on showing SpeeGuru switched on. Signed with this identity, the
# app is identified by its bundle identifier and this certificate instead, and
# grants survive rebuilds.
#
# The certificate is self-signed, valid for ten years, and trusted for code
# signing only, in this user's trust settings. macOS asks for the login password
# once to record that trust, and may ask once whether codesign may use the key.
# The private key exists only in the login keychain; the temporary files used to
# import it are deleted. Run once per Mac; running again changes nothing.
set -euo pipefail
NAME="SpeeGuru Local Signing"
KEYCHAIN="$HOME/Library/Keychains/login.keychain-db"
if security find-identity -v -p codesigning "$KEYCHAIN" | grep -q "\"$NAME\""; then
    echo "present: $NAME"
    exit 0
fi
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cat > "$WORK/cert.cnf" <<CNF
[req]
distinguished_name = dn
x509_extensions = ext
prompt = no
[dn]
CN = $NAME
[ext]
basicConstraints = critical,CA:false
keyUsage = critical,digitalSignature
extendedKeyUsage = critical,codeSigning
CNF
PASS="$(openssl rand -hex 16)"
openssl req -x509 -newkey rsa:3072 -nodes -days 3650 -config "$WORK/cert.cnf" \
    -keyout "$WORK/key.pem" -out "$WORK/cert.pem" 2>/dev/null
openssl pkcs12 -export -legacy -inkey "$WORK/key.pem" -in "$WORK/cert.pem" \
    -name "$NAME" -passout "pass:$PASS" -out "$WORK/identity.p12"
security import "$WORK/identity.p12" -k "$KEYCHAIN" -P "$PASS" -T /usr/bin/codesign >/dev/null
security add-trusted-cert -p codeSign -k "$KEYCHAIN" "$WORK/cert.pem"
security find-identity -v -p codesigning "$KEYCHAIN" | grep "\"$NAME\"" || {
    echo "the identity was imported but is not valid for code signing" >&2
    exit 1
}
echo "created: $NAME"
