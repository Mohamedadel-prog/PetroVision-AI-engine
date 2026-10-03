from ultralytics import RTDETR

def export_rtdetr_to_onnx():
    print("ONNX...")
    
    
    model = RTDETR("app/models/weights/best.pt") 
    
     
    success = model.export(format="onnx", dynamic=True)
    
    print(f"  {success}")

if __name__ == "__main__":
    export_rtdetr_to_onnx()