> **ไฟล์นี้ถูกแทนแล้วด้วย `ch2_literature_review.md`** (บทที่ 2 ฉบับเต็ม) เก็บไว้เป็นประวัติเท่านั้น

# บทที่ 2 (ส่วนเพิ่ม) ทฤษฎีที่ใช้จริงแต่ยังไม่มีในร่าง

> ร่างบทที่ 2 ปัจจุบัน (หัวข้อ 9.1–9.6 ในไฟล์ร่าง) ครอบคลุมการลาออก แมชชีนเลิร์นนิง และอัลกอริทึมไว้แล้ว
> ไฟล์นี้รวบรวม**แนวคิดที่ใช้จริงในบทที่ 3–4 แต่ยังไม่ได้อธิบายในร่าง** ให้เลือกแทรกเป็นหัวข้อย่อย
> **รายการอ้างอิงท้ายไฟล์ต้องตรวจกับต้นฉบับก่อนใส่ในเล่ม** (ปี เลขหน้า ชื่อวารสาร) และจัดรูปแบบตามที่หลักสูตรกำหนด

---

## 2.x.1 Average Precision

เมื่อคลาสบวกมีสัดส่วนน้อย ตัวชี้วัดที่อิงคลาสลบจำนวนมาก เช่น Accuracy และ ROC-AUC มักให้ภาพที่ดีเกินจริง
เส้นโค้ง Precision–Recall จึงเหมาะกว่าสำหรับข้อมูลไม่สมดุล [Saito & Rehmsmeier, 2015]

Average Precision สรุปเส้นโค้ง Precision–Recall เป็นค่าเดียว

AP = Σₙ (Rₙ − Rₙ₋₁) · Pₙ

เมื่อ Pₙ และ Rₙ คือ precision และ recall ที่ threshold ลำดับที่ n
สูตรนี้เป็นผลรวมแบบขั้นบันได ไม่ใช่การประมาณพื้นที่ด้วยวิธี trapezoid งานนี้จึงใช้ชื่อ Average Precision แทน PR-AUC

ค่า AP ของตัวทำนายที่ไม่มีความสามารถจำแนกเท่ากับ prevalence ของชุดข้อมูล
ดังนั้นต้องอ่านค่า AP เทียบกับ prevalence เสมอ เช่น AP 0.035 ที่ prevalence 0.024 หมายถึงดีกว่าการสุ่ม 1.46 เท่า

## 2.x.2 Precision และ Recall ที่งบตรวจ Top-K

ในการใช้งานจริง ฝ่ายบุคคลมีเวลาจำกัด จึงตรวจได้เพียง K คนที่คะแนนสูงสุด
Precision@K คือสัดส่วนคนที่ลาออกจริงใน K คนนั้น Recall@K คือสัดส่วนคนที่ลาออกทั้งหมดที่อยู่ใน K คนนั้น
Lift คือ Precision@K หารด้วย prevalence บอกว่าดีกว่าการสุ่มกี่เท่า

## 2.x.3 การจัดการคลาสไม่สมดุล

**การให้น้ำหนักคลาส (class weight)** เพิ่มน้ำหนักความผิดพลาดของคลาสบวกในฟังก์ชันสูญเสีย
ค่า `balanced` ของ scikit-learn ให้น้ำหนักแต่ละคลาสเป็น n / (k · nₖ) เมื่อ n คือจำนวนแถวทั้งหมด k คือจำนวนคลาส และ nₖ คือจำนวนแถวของคลาสนั้น

**SMOTE** (Synthetic Minority Over-sampling Technique) สร้างแถวคลาสบวกใหม่บนเส้นตรงระหว่างแถวคลาสบวกกับเพื่อนบ้านใกล้สุด [Chawla et al., 2002]
ข้อควรระวังมี 2 ข้อ
(1) ต้องทำหลังแบ่งข้อมูลและเฉพาะในชุดฝึก ไม่เช่นนั้นแถวสังเคราะห์จะรั่วเข้าชุดประเมิน
(2) การปรับสมดุลทำให้ค่าความน่าจะเป็นที่ทำนายสูงเกินจริง ต้องปรับเทียบก่อนนำไปใช้ [van den Goorbergh et al., 2022]

## 2.x.4 การปรับเทียบค่าความน่าจะเป็น

แบบจำลองที่จัดอันดับได้ดีอาจให้ค่าความน่าจะเป็นที่ไม่ตรงกับความถี่จริง [Niculescu-Mizil & Caruana, 2005; Van Calster et al., 2019]

**Platt scaling** fit ฟังก์ชัน sigmoid p = 1 / (1 + exp(A·s + B)) กับคะแนน s [Platt, 1999]
เป็นฟังก์ชันเพิ่มแบบโมโนโทน จึงไม่เปลี่ยนลำดับของคะแนน

**Isotonic regression** fit ฟังก์ชันขั้นบันไดที่ไม่ลดลง [Zadrozny & Elkan, 2002]
ยืดหยุ่นกว่า Platt แต่รวมคะแนนหลายค่าเป็นค่าเดียว จึงอาจทำให้ลำดับเสมอกันมากขึ้น

ตัวปรับเทียบต้อง fit จากข้อมูลที่แบบจำลองไม่เคยเห็น เช่น คะแนน out-of-fold

## 2.x.5 ตัวชี้วัดคุณภาพค่าความน่าจะเป็น

**Brier score** = (1/N) Σ (pᵢ − yᵢ)² ค่ายิ่งต่ำยิ่งดี

**Expected Calibration Error (ECE)** แบ่งค่าความน่าจะเป็นเป็น B ช่วง แล้วเฉลี่ยผลต่างระหว่างค่าที่ทำนายกับอัตราที่เกิดจริงในแต่ละช่วง ถ่วงด้วยจำนวนแถว [Naeini et al., 2015]

ECE = Σ_b (n_b / N) · | ȳ_b − p̄_b |

ข้อจำกัด: เมื่อ prevalence ต่ำมาก ค่าความน่าจะเป็นส่วนใหญ่จะอยู่ในช่วงแรก ECE แบบช่วงเท่ากันจึงบอกข้อมูลได้น้อย (พบจริงในหัวข้อ 4.5.1)

**Reliability diagram** พล็อตค่าที่ทำนายเฉลี่ยกับอัตราที่เกิดจริงของแต่ละช่วง แบบจำลองที่ปรับเทียบดีจะอยู่บนเส้นทแยง

## 2.x.6 การประเมินแบบจำลองที่ข้อมูลมีลำดับเวลา

การสุ่มแบ่งแถวทำให้แบบจำลองเห็นข้อมูลจากอนาคต ผลจึงสูงเกินจริง [Kaufman et al., 2012]
ข้อมูลที่มีลำดับเวลาควรแบ่งตามเวลา และใช้ cross-validation ที่เคารพลำดับเวลา [Bergmeir & Benítez, 2012]

**Expanding window** ให้ fold ถัดไปใช้ข้อมูลฝึกยาวขึ้นเรื่อยๆ และประเมินช่วงถัดไปเสมอ

**Embargo** คือช่วงเว้นระหว่างข้อมูลฝึกกับข้อมูลประเมิน
เมื่อตัวแปรผลลัพธ์มองไปข้างหน้า 90 วัน แถวท้ายของชุดฝึกจะมีหน้าต่างทับกับช่วงประเมิน ช่วงเว้นต้องยาวอย่างน้อยเท่าหน้าต่างนี้

## 2.x.7 Cluster bootstrap

Bootstrap ประมาณช่วงความเชื่อมั่นโดยสุ่มตัวอย่างซ้ำแบบใส่คืน [Efron & Tibshirani, 1993]
เมื่อหลายแถวมาจากหน่วยเดียวกัน เช่น พนักงานคนเดียวกันหลายเดือน ต้องสุ่มทั้งกลุ่ม (cluster) ไม่ใช่สุ่มรายแถว [Field & Welsh, 2007]

**Paired bootstrap** ใช้ชุดตัวอย่างเดียวกันประเมินทุกวิธีในแต่ละรอบ แล้วคำนวณผลต่าง
ได้ช่วงความเชื่อมั่นของผลต่างโดยตรง ซึ่งเหมาะกว่าการดูว่าช่วงของสองวิธีทับกันหรือไม่

## 2.x.8 Model Card

Model Card เป็นเอกสารประกอบแบบจำลองที่ระบุวัตถุประสงค์ ข้อมูล ผลการประเมิน ข้อจำกัด และข้อพิจารณาเชิงจริยธรรม [Mitchell et al., 2019]

---

## รายการอ้างอิงที่ต้องตรวจก่อนใช้

- Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences, 191*, 192–213.
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research, 16*, 321–357.
- Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.
- Field, C. A., & Welsh, A. H. (2007). Bootstrapping clustered data. *Journal of the Royal Statistical Society: Series B, 69*(3), 369–390.
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), 1–21.
- Mitchell, M., et al. (2019). Model cards for model reporting. *Proceedings of the Conference on Fairness, Accountability, and Transparency*, 220–229.
- Naeini, M. P., Cooper, G. F., & Hauskrecht, M. (2015). Obtaining well calibrated probabilities using Bayesian binning. *Proceedings of AAAI*, 2901–2907.
- Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of ICML*, 625–632.
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*, 61–74.
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE, 10*(3), e0118432.
- Van Calster, B., McLernon, D. J., van Smeden, M., Wynants, L., & Steyerberg, E. W. (2019). Calibration: The Achilles heel of predictive analytics. *BMC Medicine, 17*, 230.
- van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models. *Journal of the American Medical Informatics Association, 29*(9), 1525–1534.
- Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. *Proceedings of ACM SIGKDD*, 694–699.
