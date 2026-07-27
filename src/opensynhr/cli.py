import argparse, json
from dataclasses import asdict
from opensynhr.config import load_scenario

def main():
    p=argparse.ArgumentParser(prog='opensynhr')
    s=p.add_subparsers(dest='cmd',required=True)
    v=s.add_parser('validate-config'); v.add_argument('path')
    a=p.parse_args()
    if a.cmd=='validate-config': print(json.dumps(asdict(load_scenario(a.path)),indent=2)); return 0
    return 1

if __name__=='__main__': raise SystemExit(main())
