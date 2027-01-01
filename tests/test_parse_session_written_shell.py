"""parse_session --written: the paths one shell command writes, by claudit's write model."""
import _util
import pytest

_SW = _util.load(_util.script("_shell_writes.py"))
_W, _WIN = "/w", "C:\\work"
# N holds 64 * 2**13 characters; each `Z=$N` spends that much of the 4M expansion budget
_CHAIN = "A=" + "x" * 64 + "".join(f"; {chr(66 + i)}=${chr(65 + i)}${chr(65 + i)}" for i in range(13))
_PY = "python3 - <<'PY'\n%s\nPY"


@pytest.mark.parametrize("command, cwd, expected", [
    ("echo hi > out.txt; cat a.py >> log.txt; ls 2> err.log", _W, ["/w/out.txt", "/w/log.txt", "/w/err.log"]),
    ("make &> a.log; make >& b.log 2>&1; echo x 01>& c.log; echo a >| d.txt; echo b &>> e.txt", _W,
     ["/w/a.log", "/w/b.log", "/w/c.log", "/w/d.txt", "/w/e.txt"]),
    ("echo x 2>&1; python3 x.py > /dev/null 2>&1", _W, []),
    ("cp a b 2>", _W, []),
    ("echo x > $(pwd)/f; echo x > *.txt; touch $X/f", _W, []),
    ("echo x > 'a b.txt'; echo x > ~/f.txt", _W, ["/w/a b.txt"]),
    ("cat a | tee -a copy.txt b.txt", _W, ["/w/copy.txt", "/w/b.txt"]),
    ("sed -i 's/a/b/' f.py; sed 's/a/b/' g.py", _W, ["/w/f.py"]),
    ("cat x | grep y > z.txt", _W, ["/w/z.txt"]),
    ("mkdir -p a/b c; touch x y x; touch -- -name", _W, ["/w/a/b", "/w/c", "/w/x", "/w/y", "/w/-name"]),
    ("cp src.txt dst/; cp a b", _W, ["/w/dst/src.txt", "/w/b"]),
    ("mv a.txt b.txt dir; cp -t out c", _W, ["/w/dir/a.txt", "/w/dir/b.txt", "/w/out/c"]),
    ("install -m 755 tool /usr/local/bin/", _W, ["/usr/local/bin/tool"]),
    ("cp --weird a b", _W, []),
    ("mktemp -d probe.XXXXXX; mktemp -p /scratch x.XXX", _W, ["/w/probe.XXXXXX"]),
    ("git worktree add ../wt -b br; git clone https://example.com/y/repo.git", _W, ["/wt", "/w/repo"]),
    ("gh repo clone owner/repo dir -- --depth 1", _W, ["/w/dir"]),
    ("curl -o out.bin https://example.com/y; ln -s src link; git checkout -- f.py", _W,
     ["/w/out.bin", "/w/link", "/w/f.py"]),
    ("tar -xf a.tar -C out; perl -pi -e 's/a/b/' f.txt", _W, ["/w/out", "/w/f.txt"]),
    ("rsync -a src mirror/; unzip a.zip -d ex; wget https://example.com/f.txt; gcc -o prog a.c; pdftotext a.pdf o.txt; "
     "initdb -D pg; rustfmt r.rs; git restore g.py; git init repo2; python3 -m venv .venv; curl -O file:///x/y.bin; ln -t lnk a",
     _W, ["/w/" + p for p in ("mirror", "ex", "f.txt", "prog", "o.txt", "pg", "r.rs", "g.py", "repo2", ".venv", "y.bin", "lnk")]),
    ("rsync -n a b; unzip -l a.zip -d ex; gcc --version -o p; initdb -s -D pg; rustfmt --check r.rs; git restore -S g.py; "
     "perl -c -pi x; tar -cf a.tar -C src; curl https://example.com/q", _W, []),
    ("cat > out.md <<EOF\nhi > not.txt\nEOF", _W, ["/w/out.md"]),
    ("mkdir -p {x,y}/z; touch f{1..3}.txt", _W, ["/w/x/z", "/w/y/z"]),
    ("cd sub && echo x > f.txt; cd ..; touch a", _W, ["/w/sub/f.txt", "/w/a"]),
    ("cd $UNKNOWN && echo x > f.txt", _W, []),
    ('D=out; touch $D/f.txt; export E=o2 && mkdir "$E"', _W, ["/w/out/f.txt", "/w/o2"]),
    ("(cd sub && touch a) && touch b; ( echo x ) > o.txt", _W, ["/w/sub/a", "/w/b", "/w/o.txt"]),
    ("d=$(mktemp -d t.XXXX) && touch x; e=$(cd /scratch && mkdir q)", _W, ["/w/t.XXXX", "/w/x", "/scratch/q"]),
    ("(( a > b )); (( a > b )) > o.txt", _W, ["/w/o.txt"]),
    ("{ echo a; echo b; } > g.txt", _W, ["/w/g.txt"]),
    ('bash -c "echo x > f.txt"; bash -c \'cd sub; echo x > g.txt\'; touch h', _W, ["/w/f.txt", "/w/sub/g.txt", "/w/h"]),
    ("mkdir -p out; for f in a b; do touch out/$f.txt; done", _W, ["/w/out", "/w/out/a.txt", "/w/out/b.txt"]),
    ("for f in *.c; do touch $f; touch x; done; while read l; do echo $l >> l.txt; done < in", _W, ["/w/x", "/w/l.txt"]),
    ("if make; then cp prog bin/; else touch failed; fi > log", _W, ["/w/bin/prog", "/w/failed", "/w/log"]),
    ("sudo -u me touch /etc/x.conf; env A=1 touch a; time -p touch b; timeout 5 touch c; sudo --odd touch d", _W, ["/etc/x.conf", "/w/a", "/w/b", "/w/c"]),
    ("echo $(touch inner) > out; grep 'for x' f > g", _W, ["/w/inner", "/w/out", "/w/g"]),
    ("if x; then cd sub; fi; touch a /b; cd /s || cd /t; touch c", _W, ["/b"]),
    ("cd ~ && touch a; cd /x; cd -; touch b; cd /y | touch c", _W, []),
    ("cd one; " + _PY % "open('o.txt', 'w').write('x')" + "\ncd /two; python3 -c \"open('p', 'w')\"", _W, ["/w/one/o.txt", "/two/p"]),
    (_PY % "open('o.txt', 'w').write('x')\nwith open('w.txt', 'a') as f:\n    f.write('x')", _W, ["/w/o.txt", "/w/w.txt"]),
    ("python3 -c \"from pathlib import Path; Path('p.txt').write_text('x')\"; python3 -c 'p = \"q.txt\"; open(p, \"w\")'", _W,
     ["/w/p.txt", "/w/q.txt"]),
    ("python3 -c \"print(open('r.txt').read())\"; " + _PY % "import sys\nsys.stdout.write('x')", _W, []),
    (_PY % "import os\nopen(os.devnull, 'w')\nopen('/dev/null', 'w').write('x')", _W, []),
    (_PY % "for n in ['a', 'b']:\n    open(n + '.txt', 'w').write('x')", _W, ["/w/a.txt", "/w/b.txt"]),
    (_PY % "def save(p):\n    open(p, 'w').write('x')\nsave('h.txt')", _W, ["/w/h.txt"]),
    ("echo x > out.txt; cd pkg && touch f.py", _WIN, ["C:\\work\\out.txt", "C:\\work\\pkg\\f.py"]),
    ("cp a.txt 'D:\\dest\\'", _WIN, ["D:\\dest\\a.txt"]),
    ("touch /abs/x rel/x", "", ["/abs/x", "rel/x"]),
    ("( " * 32 + "touch a" + " )" * 32, _W, ["/w/a"]),
    ("( " * 33 + "touch a" + " )" * 33, _W, []),
    ("touch a" + " " * 999_993, _W, ["/w/a"]),
    ("touch a" + " " * 999_994, _W, []),
    (_CHAIN + "; Z=$N" * 4 + "; touch $A/f", _W, ["/w/" + "x" * 64 + "/f"]),
    (_CHAIN + "; Z=$N" * 6 + "; touch b; touch $A/f", _W, ["/w/b"]),
    (_CHAIN + "; touch $O/f", _W, []),
])
def test_write_paths(command, cwd, expected):
    assert _SW.write_paths(command, cwd) == expected
