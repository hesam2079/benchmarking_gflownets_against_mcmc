import sys
import subprocess
import importlib.util

def install_and_import(package):
    if importlib.util.find_spec(package) is None:
        print(f"❌ {package} not found.")
        return False
    return True

print("="*60)
print("🔍 STARTING FULL ENVIRONMENT DIAGNOSTIC")
print("="*60)

# --- 1. Python & System ---
import platform
print(f"💻 System: {platform.system()} {platform.release()}")
print(f"🐍 Python: {sys.version.split()[0]}")

# --- 2. PyTorch & CUDA (The Engine) ---
print("\n--- [CORE] Deep Learning Engine ---")
try:
    import torch
    print(f"✅ PyTorch: {torch.__version__}")
    
    cuda_avail = torch.cuda.is_available()
    print(f"Example Tensor Device: {torch.tensor([1.0]).device}")
    
    if cuda_avail:
        print(f"✅ CUDA Available: Yes")
        print(f"   CUDA Version: {torch.version.cuda}")
        print(f"   CUDNN Version: {torch.backends.cudnn.version()}")
        print(f"   GPU Count: {torch.cuda.device_count()}")
        print(f"   Active GPU: {torch.cuda.get_device_name(0)}")
        
        # Test Calculation on GPU
        x = torch.randn(1000, 1000).cuda()
        y = torch.matmul(x, x)
        print("✅ GPU Computation Test: Passed (Matrix Multiplication)")
    else:
        print("❌ CUDA NOT AVAILABLE! (Code will run on CPU, slow for GFlowNet)")
except ImportError as e:
    print(f"❌ PyTorch Critical Error: {e}")

# --- 3. GNN Stack (The Tricky Part) ---
print("\n--- [GNN] Graph Neural Networks Stack ---")
try:
    import torch_geometric
    print(f"✅ PyTorch Geometric: {torch_geometric.__version__}")
    
    # Checking dependencies explicitly
    deps = ['torch_scatter', 'torch_sparse', 'torch_cluster', 'torch_spline_conv']
    all_deps_ok = True
    for dep in deps:
        try:
            mod = __import__(dep)
            print(f"✅ {dep}: {mod.__version__}")
        except ImportError:
            print(f"⚠️ {dep}: NOT FOUND or Compilation Failed (GNN models might fail)")
            all_deps_ok = False
        except Exception as e:
            print(f"❌ {dep}: Error loading - {e}")
            all_deps_ok = False
            
    if all_deps_ok:
        # Runtime GNN Test
        from torch_geometric.nn import GCNConv
        from torch_geometric.data import Data
        
        # Create a dummy graph
        edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
        x = torch.randn(3, 16) # 3 nodes, 16 features
        if cuda_avail:
            edge_index = edge_index.cuda()
            x = x.cuda()
            
        conv = GCNConv(16, 32)
        if cuda_avail:
            conv = conv.cuda()
            
        out = conv(x, edge_index)
        print(f"✅ GNN Runtime Test: Passed (Output shape: {out.shape})")
    else:
        print("❌ GNN Stack incomplete. Re-install torch-scatter/sparse carefully.")

except ImportError:
    print("❌ PyTorch Geometric not found.")

# --- 4. Scientific & Utils ---
print("\n--- [UTILS] Scientific & Tools ---")
libs = {
    "numpy": "NumPy",
    "pandas": "Pandas",
    "scipy": "SciPy",
    "networkx": "NetworkX",
    "matplotlib": "Matplotlib",
    "seaborn": "Seaborn",
    "hydra": "Hydra",
    "tqdm": "TQDM"
}

for lib_key, lib_name in libs.items():
    try:
        mod = __import__(lib_key)
        # Handle library-specific version attributes
        ver = getattr(mod, '__version__', 'Installed (No __version__)')
        print(f"✅ {lib_name}: {ver}")
    except ImportError:
        print(f"❌ {lib_name}: Not Installed")

print("\n" + "="*60)
print("🏁 DIAGNOSTIC COMPLETE")
print("="*60)
