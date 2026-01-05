import tkinter as tk
from tkinter import *
import joblib
import pandas as pd
from tkinter import messagebox

master = tk.Tk()
master.title("DỰ ĐOÁN ĐỘ PHỔ BIẾN CỦA GAME TRÊN STEAM SAU 1 NĂM PHÁT HÀNH")
tk.Label(master, text="Nhập các thông tin dưới đây").grid(column=0, row=0)

entries = []

def create_entry(label_text, row):
    tk.Label(master, text=label_text).grid(column=0, row=row)
    entry = Entry(master, width=50)
    entry.grid(column=1, row=row)
    entries.append(entry)
    return entry

s1 = create_entry("Độ tuổi giới hạn", 1)
s2 = create_entry("Giá", 2)
s3 = create_entry("Số bản DLC", 3)
s4 = create_entry("Mô tả chi tiết (1:Có,0:Không)", 4)
s5 = create_entry("Tổng quát (1:Có,0:Không)", 5)
s6 = create_entry("Mô tả ngắn (1:Có,0:Không)", 6)
s7 = create_entry("hình ảnh tiêu đề (1:Có,0:Không)", 7)
s8 = create_entry("website (1:Có,0:Không)", 8)
s9 = create_entry("Liên kết hỗ trợ (1:Có,0:Không)", 9)
s10 = create_entry("Email hỗ trợ (1:Có,0:Không)", 10)
s11 = create_entry("Hỗ trợ trên HĐH mac (1:Có,0:Không)", 11)
s12 = create_entry("Hỗ trợ trên HĐH linux (1:Có,0:Không)", 12)
s13 = create_entry("Ghi chú (1:Có,0:Không)", 13)
s14 = create_entry("Số lượng ngôn ngữ hỗ trợ", 14)
s15 = create_entry("Số lượng ngôn ngữ hỗ trợ qua audio", 15)
s16 = create_entry("Số package", 16)
s17 = create_entry("Số lượng công ty phát triển", 17)
s18 = create_entry("Số lượng công ty phát hành", 18)
s19 = create_entry("Số lượng danh mục đáp ứng", 19)
s20 = create_entry("Số lượng thể loại đáp ứng", 20)
s21 = create_entry("Số lượng hình ảnh về game", 21)
s22 = create_entry("Số lượng đoạn phim về game", 22)

def predict():
    newdata = {
        'required_age': s1.get(),
        'price': s2.get(),
        'dlc_count': s3.get(),
        'detailed_description': s4.get(),
        'about_the_game': s5.get(),
        'short_description': s6.get(),
        'header_image': s7.get(),
        'website': s8.get(),
        'support_url': s9.get(),
        'support_email': s10.get(),
        'mac': s11.get(),
        'linux': s12.get(),
        'notes': s13.get(),
        'supported_languages': s14.get(),
        'full_audio_languages': s15.get(),
        'packages': s16.get(),
        'developers': s17.get(),
        'publishers': s18.get(),
        'categories': s19.get(),
        'genres': s20.get(),
        'screenshots': s21.get(),
        'movies': s22.get()
    }

    df = pd.DataFrame(newdata, index=[0])
    model = joblib.load(r'D:\Project\Data Minning\Draft file\optimized_model_3_class.pkl')
    new_sample = df
    print(new_sample)
    prediction = model.predict(new_sample)
    messagebox.showinfo("Prediction Result", f'Dự đoán review_category cho mẫu mới: {prediction[0]}')

predict_button = tk.Button(master, text='Hiển thị độ phổ biến dự đoán', command=predict)
predict_button.grid(row=23, column=1, sticky=tk.W, pady=4)

def handle_enter(event):
    current = event.widget
    try:
        current_index = entries.index(current)
        if current_index == len(entries) - 1:
            predict()
        else:
            entries[current_index + 1].focus_set()
    except ValueError:
        pass

for entry in entries:
    entry.bind('<Return>', handle_enter)

entries[0].focus_set()

master.mainloop()