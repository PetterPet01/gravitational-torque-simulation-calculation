import requests

url = "http://192.168.20.156:8088/v1/ocr"
file_path = "/home/pet/Downloads/dich_vu_tao_bill_chuyen_tien_gia_tran_lan_tren_mang_ngan_hang_noi_gi_15273114022025.jpg"

try:
    with open(file_path, "rb") as f:
        # The API Gateway handles 'file', 'model', and 'include_image_base64'
        files = {
            "file": ("/home/pet/Downloads/dich_vu_tao_bill_chuyen_tien_gia_tran_lan_tren_mang_ngan_hang_noi_gi_15273114022025.jpg", f, "application/pdf")
        }
        data = {
            "model": "mistral-ocr-latest",
            "include_image_base64": "false" 
        }
        
        response = requests.post(url, files=files, data=data)
        print(response.json())
        
except FileNotFoundError:
    print(f"Please place an '{file_path}' in this directory to test the upload.")