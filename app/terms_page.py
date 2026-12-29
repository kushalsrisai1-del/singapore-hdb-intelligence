"""Terms and Conditions: plain-language conditions for using the app."""

from __future__ import annotations

import notices
import page_ui as ui
import streamlit as st

st.set_page_config(page_title="HDB Intelligence · Terms", page_icon="📄",
                   layout="wide")

ui.header("Terms", "Read the rules for using this site.", "about")
st.container(key="reading").markdown(f"""
Last updated: 28 December 2026

By using this app, you agree to these terms. If you do not agree, please do not use it.

### 1. What this app is
A free, independent student project for learning and general information. It is not affiliated
with or endorsed by HDB or any government agency.

### 2. Estimates are not valuations or advice
- Estimated prices are worked out from past sales. The actual price of a flat can be very
  different.
- They are not official valuations, offers, or financial, legal or property advice.
- Before you buy, sell or borrow, check official HDB sources and speak to a qualified
  professional.

### 3. Accuracy and availability
- The data and results may contain errors, be out of date or change without notice.
- The app is provided "as is", without guarantees. It may be slow, unavailable or removed at any
  time.

### 4. Fair use
Please do not try to disrupt or overload the app, get around its security, or present its
estimates as official valuations.

### 5. Data and software
- The data contains information from data.gov.sg, used under the
  [Singapore Open Data Licence version 1.0]({notices.LICENCE_URL}). The full notice is at the
  bottom of every page.
- The project's own code is under the MIT licence. Other software and the map background have
  their own licences.

### 6. Responsibility
As far as the law allows, the author is not responsible for losses that come from using this app
or relying on its estimates.

### 7. Outside services
Hosting and maps are provided by other companies under their own terms. The Privacy page
explains what they receive.

### 8. Changes
These terms may be updated. The date at the top shows the latest version.
""")
