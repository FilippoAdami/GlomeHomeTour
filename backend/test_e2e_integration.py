import urllib.request
import json
import time

BASE_API = "http://localhost:8000"
BASE_WEB = "http://localhost:5173"

def run_tests():
    print("==================================================")
    print(" Glome Home Tour End-to-End Integration Test Suite")
    print("==================================================")

    # 1. Health check
    print("\n[1/8] Verifying Backend Health API...")
    req = urllib.request.urlopen(f"{BASE_API}/api/health")
    assert req.status == 200
    res = json.loads(req.read().decode())
    print("  -> OK:", res)

    # 2. Authenticate
    print("\n[2/8] Testing Agent Authentication (/api/auth/signin)...")
    payload = json.dumps({"email": "agent@example.com", "password": "Password123!"}).encode()
    req = urllib.request.Request(f"{BASE_API}/api/auth/signin", data=payload, headers={"Content-Type": "application/json"})
    res = json.loads(urllib.request.urlopen(req).read().decode())
    token = res["token"]
    user = res["user"]
    print(f"  -> Authenticated as: {user['displayName']} ({user['email']})")

    # 3. Organization Membership
    print("\n[3/8] Checking Organization Workspace (/api/org)...")
    req = urllib.request.Request(f"{BASE_API}/api/org", headers={"Authorization": f"Bearer {token}"})
    org_res = json.loads(urllib.request.urlopen(req).read().decode())
    org = org_res["org"]
    member = org_res["member"]
    print(f"  -> Organization: {org['name']} (Plan: {org['plan'].upper()})")
    print(f"  -> Role: {member['role'].upper()}")

    # 4. Property Listing & Synchronization
    print("\n[4/8] Fetching Organization Properties (/api/properties)...")
    req = urllib.request.Request(f"{BASE_API}/api/properties", headers={"Authorization": f"Bearer {token}"})
    props = json.loads(urllib.request.urlopen(req).read().decode())
    print(f"  -> Found {len(props)} properties in workspace")
    for p in props:
        print(f"     * [{p['id']}] {p['address']} - Status: {p['status']}")
    
    prop = next(p for p in props if p["id"] == "demo-bedroom")

    # 5. Pipeline Tracking API
    print(f"\n[5/8] Checking Reconstruction Pipeline Status (/api/properties/{prop['id']}/pipeline)...")
    req = urllib.request.Request(f"{BASE_API}/api/properties/{prop['id']}/pipeline", headers={"Authorization": f"Bearer {token}"})
    pipeline_res = json.loads(urllib.request.urlopen(req).read().decode())
    print("  -> Pipeline job info returned successfully")

    # 6. Share Link Creation
    print(f"\n[6/8] Generating One-Tap Share Link (/api/properties/{prop['id']}/share)...")
    req = urllib.request.Request(
        f"{BASE_API}/api/properties/{prop['id']}/share",
        data=b"{}",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    )
    share_res = json.loads(urllib.request.urlopen(req).read().decode())
    share_id = share_res["shareId"]
    print(f"  -> Created Share ID: {share_id}")

    # 7. Public Anonymous Tour Resolution (No Bearer Token)
    print(f"\n[7/8] Testing Public Unauthenticated Tour Resolution (/api/tour/{share_id})...")
    req = urllib.request.urlopen(f"{BASE_API}/api/tour/{share_id}")
    tour_data = json.loads(req.read().decode())
    print(f"  -> Tour Address: {tour_data['address']}")
    print(f"  -> Mesh Asset:  {tour_data['meshUrl']}")
    print(f"  -> Splat Asset: {tour_data['splatUrl']}")
    assert tour_data["address"] == "Demo Bedroom Scene"

    req_obj = urllib.request.urlopen(f"{BASE_API}/api/tour/{share_id}/objects")
    objs_data = json.loads(req_obj.read().decode())
    cat_count = len(objs_data["categories"])
    print(f"  -> Resolved {cat_count} 3D semantic categories:")
    for cat in objs_data["categories"]:
        print(f"     - {cat['icon']} {cat['label']} ({cat['count']} instance(s))")

    # 8. Web Tour Viewer Frontend
    print(f"\n[8/8] Verifying React Web Tour Viewer at {BASE_WEB}/tour/{share_id}...")
    web_res = urllib.request.urlopen(f"{BASE_WEB}/tour/{share_id}")
    assert web_res.status == 200
    html = web_res.read().decode()
    assert "Glome" in html or "root" in html
    print("  -> Web viewer page successfully served (HTTP 200 OK)")

    print("\n==================================================")
    print(" ✓ ALL 8 END-TO-END INTEGRATION CHECKS PASSED")
    print("==================================================")

if __name__ == "__main__":
    run_tests()
