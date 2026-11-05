# Nhóm 57 paper theo cây A/B/C

Mỗi paper xuất hiện đúng **một lần**. Cây chia theo **bằng chứng dùng để suy ra thuộc tính vật lý**, không chia theo tên mô hình.

- **A — Trước khi chạm (27 paper):** nhìn ảnh/mô hình 3D hoặc dùng mô tả. Có LLM/VLM, nhưng cũng có học giám sát từ ảnh, chuyển nhãn mẫu và mô phỏng.
- **B — Quan sát chuyển động (8 paper):** xem vật chuyển động thế nào, đôi khi sau một tác động đã biết, rồi suy ngược tham số.
- **C — Sau khi chạm (18 paper):** dùng xúc giác, lực/áp suất hoặc phản ứng của robot, có thể chủ động chọn thao tác thăm dò.
- **Ngoài cây (4 paper):** bài chọn/chấm tư thế gắp, không có bước ước lượng thuộc tính vật lý kiểm chứng được. Giữ PDF để tham khảo nhưng không tính là estimator.

Trong B3, A04 dùng cú va chạm tạo chuyển động rồi suy từ video; vì dữ liệu được dùng để ước lượng là chuyển động, bài được xếp ở B. Trong C4, A01/A02/A03 dùng thao tác chủ động để suy CoM hoặc phân bố khối lượng. Những bài dùng VLM chỉ tạo nhãn lúc huấn luyện (PhysVGGT, PIXIE, UniPixie, VoMP) được xếp theo cách mô hình suy luận lúc gặp vật mới.

`manifest_grouped.csv` cho biết nhánh, lá, đường dẫn và nguồn từng paper. Các PDF giữ tên phương pháp như trong bộ gốc.

## Danh sách theo lá

### A1_LLM_VLM_du_doan_so (4)

DeliGrasp, PhysGen, PhysGen3D, PhysQuantAgent.

### A2_Gan_property_theo_vat_lieu (9)

NeRF2Physics, GaussianProperty, PhysGS, PUGS, PhysSplat, Phys4DGen, AURA, Efficient Structure-Guided 3D Physical Property Reasoning, SiPhy.

### A3a_Hoc_mass_ca_vat (4)

Physically Guided Visual Mass Estimation, Image2Mass++, RGB-D Mass Estimation, image2mass.

### A3b_Hoc_property_map_2D (1)

PhysVGGT.

### A3c_Hoc_property_field_3D (3)

PIXIE, UniPixie, VoMP.

### A3d_Chuyen_dau_CoM_tu_anh_mau (1)

Foundation Model-Driven Grasping.

### A4_Khop_chuyen_dong_mo_phong (2)

PhysDreamer, Physics3D.

### A5_Tinh_chat_dinh_tinh (2)

PhysObjects, GraspCoT.

### A6_Tra_bang_va_tinh_luc (1)

GraspSense.

### B1_Khop_mo_phong_voi_video (3)

GIC, PAC-NeRF, PhysTwin.

### B2_Mang_doc_video (1)

Inferring Dynamic Physical Properties from Video Foundation Models.

### B3_Biet_tac_dong_quan_sat_chuyen_dong (3)

D-REX, Learning to Slide Unknown Objects, Visual Estimation of Object Density Distribution through Observation of its Impulse Response.

### B4_LLM_de_xuat_simulator_kiem_tra (1)

LLMPhy.

### C1_Cam_bien_xuc_giac (5)

ViTacPhys, Octopi, VTV-LLM, Octopi-ViTaL, WaveTouch.

### C2_Ap_luc_ngon_tay_suy_mass (1)

Visuo-Tactile Physical-State Fusion.

### C3_Khop_tham_so_voi_phan_ung_robot (4)

Encoder-Based Inertial Property Estimation, Momentum-Based Object Parameter Estimation, Differentiable Robot-Object Interaction, Online Inertial Parameter Identification.

### C4_Chu_dong_tham_do (5)

Interactive Learning of Physical Object Properties, Behavior Synthesis via Contact-Aware Fisher Information Maximization, U-GRAPH, Active Mass Distribution Estimation, Before the Tipping Point.

### C5_Cap_nhat_niem_tin_sau_grasp (2)

Amortized Inference for Grasp Model Adaptation, Variational Neural Belief.

### C6_Thu_nghiem_trong_mo_phong (1)

Sum-GP-UCB.

### X_Chi_grasp_khong_estimate_property (4)

PhyGrasp, Center-of-Mass-Based Regrasping, GraphGrasp, AnyGrasp.

