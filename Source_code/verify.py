import hashlib,pathlib
for line in pathlib.Path('SHA256SUMS').read_text().splitlines():
 digest,path=line.split('  ',1)
 if hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()!=digest:raise ValueError(path)
print('Archive checksums verified.')
