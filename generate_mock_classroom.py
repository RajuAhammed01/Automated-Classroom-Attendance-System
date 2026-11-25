import os
import sys
import cv2
import numpy as np
import django

# Setup Django environment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'smart_attendance.settings')
django.setup()

from django.conf import settings
from attendance.models import Student
from attendance.ai_engine import face_engine

def make_free_space_avatar(w=115, h=130):
    """
    Creates a professional studio avatar profile picture for unoccupied / free space desks.
    """
    avatar = np.full((h, w, 3), (225, 230, 238), dtype=np.uint8)
    for y in range(h):
        ratio = y / h
        avatar[y, :] = [int(232 - ratio * 45), int(235 - ratio * 40), int(242 - ratio * 32)]

    cx = w // 2
    # Torso / Shoulders silhouette
    cv2.ellipse(avatar, (cx, h + 8), (48, 52), 0, 0, 360, (120, 130, 145), -1)
    cv2.ellipse(avatar, (cx, h + 8), (48, 52), 0, 0, 360, (95, 105, 120), 2)

    # Neck
    cv2.rectangle(avatar, (cx - 11, 66), (cx + 11, 86), (150, 160, 175), -1)

    # Head silhouette
    cv2.circle(avatar, (cx, 48), 26, (140, 150, 165), -1)
    cv2.circle(avatar, (cx, 48), 26, (105, 115, 130), 2)

    # Pill tag at top right
    cv2.rectangle(avatar, (w - 38, 6), (w - 6, 20), (245, 158, 11), -1)
    cv2.putText(avatar, 'FREE', (w - 34, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (255, 255, 255), 1, cv2.LINE_AA)

    # Stamped ID banner at bottom of avatar
    cv2.rectangle(avatar, (0, h - 22), (w, h), (25, 30, 40), -1)
    cv2.putText(avatar, 'ID: FREE SPACE', (cx - 42, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (245, 180, 50), 1, cv2.LINE_AA)

    # Thin border
    cv2.rectangle(avatar, (0, 0), (w - 1, h - 1), (170, 180, 195), 1)
    return avatar

def generate_classroom_frames():
    mock_dir = os.path.join(settings.MEDIA_ROOT, 'mock_classroom')
    os.makedirs(mock_dir, exist_ok=True)

    # Load all 19 active students
    students_by_id = {s.student_id: s for s in Student.objects.filter(is_active=True)}
    print(f"[*] Loaded {len(students_by_id)} registered students from database.")

    # 4 rows x 6 columns = 24 desks
    cols_x = [150, 410, 670, 930, 1190, 1450]
    rows_y = [240, 430, 620, 810]

    # Seating plan: (row_idx, col_idx, student_id or None for FREE SPACE)
    # Guaranteed front-row seats: Raju (242014131), Niyamul (242014059), Free Space, Adnan (242014181)
    seating_grid = [
        # Row 0 (Front Row)
        (0, 0, '242014131'),   # Raju Ahammed
        (0, 1, '242014059'),   # Md. Niyamul Hasan (Corrected Portrait)
        (0, 2, None),          # [ FREE SPACE with Profile Picture ]
        (0, 3, '242014181'),   # Adnan Abid
        (0, 4, '223014147'),   # Md. Sabbir Hossain
        (0, 5, '233014179'),   # Rumman Hasan

        # Row 1 (Second Row)
        (1, 0, '221014036'),   # Jonaid Momen Dhrubo
        (1, 1, '223014186'),   # Tasphia Islam
        (1, 2, '231014002'),   # Saykot Biswas Shawon
        (1, 3, '232014093'),   # Mahir Shafkat Labib
        (1, 4, '233014255'),   # Mohammad Morshed Tanim
        (1, 5, None),          # [ FREE SPACE with Profile Picture ]

        # Row 2 (Third Row)
        (2, 0, '241014123'),   # Sinan Ullah Tahsin
        (2, 1, None),          # [ FREE SPACE with Profile Picture ]
        (2, 2, '242014001'),   # Jannatul Ferdous Lamia
        (2, 3, '242014016'),   # Rimjhim Rahaman
        (2, 4, '242014063'),   # Nazmus Sakib
        (2, 5, '242014064'),   # Sithi Saha

        # Row 3 (Back Row)
        (3, 0, None),          # [ FREE SPACE with Profile Picture ]
        (3, 1, '242014065'),   # S.R.M Tanzil Ahmed
        (3, 2, '242014190'),   # Shaishab Saha
        (3, 3, '243014100'),   # Md. Tarif Al Tuhabeen Taran
        (3, 4, None),          # [ FREE SPACE with Profile Picture ]
        (3, 5, '243014126'),   # Ratri Saha
    ]

    free_space_avatar = make_free_space_avatar(115, 130)

    def build_canvas(checkpoint_label, absent_ids=None):
        if absent_ids is None:
            absent_ids = set()

        # Master Canvas: 1600 x 900
        canvas = np.full((900, 1600, 3), (242, 244, 248), dtype=np.uint8)

        # Draw decorative classroom walls and flooring
        cv2.rectangle(canvas, (0, 0), (1600, 155), (225, 230, 238), -1)
        cv2.line(canvas, (0, 155), (1600, 155), (195, 205, 215), 2)

        # Draw large Chalkboard at front
        cv2.rectangle(canvas, (320, 12), (1280, 142), (32, 70, 42), -1)
        cv2.rectangle(canvas, (315, 8), (1285, 146), (140, 105, 75), 4)

        # Chalkboard Header
        cv2.putText(canvas, f"SMART ATTENDANCE - ROOM 402 ({checkpoint_label})", (360, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "Course: CSE-401 (Advanced Systems) | Dept. of Computer Science & Engineering", (360, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (167, 243, 208), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Checkpoint Verification Stream - Classroom Overview", (360, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (209, 213, 219), 1, cv2.LINE_AA)

        total_seated = 0
        total_free_spaces = 0

        p_w, p_h = 115, 130

        for row_i, col_i, sid in seating_grid:
            cx = cols_x[col_i]
            cy = rows_y[row_i]

            is_student_seated = (sid is not None and sid not in absent_ids and sid in students_by_id)

            # Profile picture placement (sits cleanly above desk with ample margin)
            px = cx - (p_w // 2)
            py = cy - 110  # Bottom of portrait reaches cy + 20

            # 1. Draw subtle drop shadow behind portrait
            cv2.rectangle(canvas, (px - 2, py - 2), (px + p_w + 2, py + p_h + 2), (200, 205, 215), -1)

            if is_student_seated:
                total_seated += 1
                st = students_by_id[sid]

                # Load and render student portrait
                photo_path = st.photo.path if st.photo else None
                if photo_path and os.path.exists(photo_path):
                    sp = cv2.imread(photo_path)
                    if sp is not None:
                        sp_res = cv2.resize(sp, (p_w, p_h), interpolation=cv2.INTER_AREA)
                        canvas[py:py+p_h, px:px+p_w] = sp_res
                else:
                    canvas[py:py+p_h, px:px+p_w] = free_space_avatar

                # Desk surface
                cv2.rectangle(canvas, (cx - 95, cy + 18), (cx + 95, cy + 46), (150, 120, 85), -1)
                cv2.rectangle(canvas, (cx - 95, cy + 18), (cx + 95, cy + 46), (110, 85, 55), 2)

                # Student Desk Nameplate Badge: [ID: ...] Name
                short_name = st.name.split()[0]
                if len(short_name) < 4 and len(st.name.split()) > 1:
                    short_name = st.name.split()[1]

                desk_label = f"ID: {st.student_id} | {short_name}"
                cv2.rectangle(canvas, (cx - 90, cy + 48), (cx + 90, cy + 72), (20, 26, 36), -1)
                cv2.rectangle(canvas, (cx - 90, cy + 48), (cx + 90, cy + 72), (16, 185, 129), 1)
                cv2.putText(canvas, desk_label, (cx - 84, cy + 64), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (52, 211, 153), 1, cv2.LINE_AA)

            else:
                total_free_spaces += 1
                # Place Free Space Profile Picture Avatar at the desk!
                canvas[py:py+p_h, px:px+p_w] = free_space_avatar

                # Desk surface
                cv2.rectangle(canvas, (cx - 95, cy + 18), (cx + 95, cy + 46), (150, 120, 85), -1)
                cv2.rectangle(canvas, (cx - 95, cy + 18), (cx + 95, cy + 46), (110, 85, 55), 2)

                # Free Space Desk Badge
                cv2.rectangle(canvas, (cx - 90, cy + 48), (cx + 90, cy + 72), (30, 35, 45), -1)
                cv2.rectangle(canvas, (cx - 90, cy + 48), (cx + 90, cy + 72), (245, 158, 11), 1)
                cv2.putText(canvas, "[ AVAILABLE SEAT ]", (cx - 76, cy + 64), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (245, 180, 50), 1, cv2.LINE_AA)

        # Scale down to standard 1280x720 HD format for camera service compatibility
        canvas_720p = cv2.resize(canvas, (1280, 720), interpolation=cv2.INTER_AREA)
        return canvas_720p, total_seated, total_free_spaces

    # 1. Master Mock Classroom (All 19 students + 5 free spaces with profile pictures)
    master_canvas, s_count, f_count = build_canvas("MASTER CLASSROOM SNAPSHOT", absent_ids=set())
    master_path = os.path.join(mock_dir, 'mock_classroom.jpg')
    cv2.imwrite(master_path, master_canvas)
    root_master_path = os.path.join(settings.MEDIA_ROOT, 'mock_classroom.jpg')
    cv2.imwrite(root_master_path, master_canvas)
    print(f"[+] Generated: mock_classroom.jpg ({s_count} students seated, {f_count} free space profile pictures)")

    # 2. Checkpoint 1 (All 19 students present)
    cp1_canvas, s_count, f_count = build_canvas("CHECKPOINT 1 - 10s BURST", absent_ids=set())
    cv2.imwrite(os.path.join(mock_dir, 'classroom_frame_01.jpg'), cp1_canvas)
    print(f"[+] Generated: classroom_frame_01.jpg ({s_count} students seated, {f_count} free spaces)")

    # 3. Checkpoint 2 (18 students present, 6 free spaces with profile pictures)
    # Raju, Niyamul, and Adnan are firmly present!
    cp2_canvas, s_count, f_count = build_canvas("CHECKPOINT 2 - 15s BURST", absent_ids={'243014126'})
    cv2.imwrite(os.path.join(mock_dir, 'classroom_frame_02.jpg'), cp2_canvas)
    print(f"[+] Generated: classroom_frame_02.jpg ({s_count} students seated, {f_count} free spaces)")

    # 4. Checkpoint 3 (18 students present, 6 free spaces with profile pictures)
    cp3_canvas, s_count, f_count = build_canvas("CHECKPOINT 3 - 20s BURST", absent_ids={'223014186'})
    cv2.imwrite(os.path.join(mock_dir, 'classroom_frame_03.jpg'), cp3_canvas)
    print(f"[+] Generated: classroom_frame_03.jpg ({s_count} students seated, {f_count} free spaces)")

    print("\n[✓] All mock classroom images updated with corrected Niyamul photo & Free Space profile pictures!")

if __name__ == '__main__':
    generate_classroom_frames()
