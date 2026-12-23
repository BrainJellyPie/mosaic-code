
"""Downloads the 32 public datasets from OpenML into the folder data."""
import json, os, urllib.request
import pandas as pd
C=os.path.join(os.path.relpath(os.path.dirname(os.path.abspath(__file__))),"..","data"); os.makedirs(C,exist_ok=True)
ids=[31,37,1590,40701,1120,44956,44977,44993,42477,44959,1489,44983, 1461,151,45547,42193,42178,45060,42712,44979,44989,44984,44973,44978,44964,45012,1471,44980,4541,44971,43672,44963]
for d in ids:
    f,j=f"{C}/{d}.parquet",f"{C}/{d}.json"
    try:
        if not os.path.exists(f):
            m=json.load(urllib.request.urlopen(f"https://www.openml.org/api/v1/json/data/{d}",timeout=60))["data_set_description"]
            url=(m.get("parquet_url") or f"https://data.openml.org/datasets/{d//10000:04d}/{d:04d}/dataset_{d}.pq").replace("http://","https://")
            b=urllib.request.urlopen(url,timeout=180).read(); open(f,"wb").write(b)
            json.dump({"name":m["name"],"target":m.get("default_target_attribute"),"version":m.get("version"),"licence":m.get("licence"),"url":url},open(j,"w"))
        D=pd.read_parquet(f); m=json.load(open(j))
        print(d,m["name"],D.shape,"target",m["target"],"na",int(D.isna().any(axis=1).sum()),f"{os.path.getsize(f)/1e6:.1f}MB",flush=True)
    except Exception as e: print(d,"ERR",type(e).__name__,str(e)[:150],flush=True)
