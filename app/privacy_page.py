"""Privacy Policy. Every statement was checked against the code or observed in a browser.

If the app starts to store data, adds a login or uses another outside service, update this page
and `notices.COOKIE_NOTICE`.
"""

from __future__ import annotations

import page_ui as ui
import streamlit as st

st.set_page_config(page_title="HDB Intelligence · Privacy", page_icon="🔒",
                   layout="wide")

ui.header("Privacy", "See what information is collected when you use this site.", "about")
st.container(key="reading").markdown("""
Last updated: 29 December 2026

### In short
This app does not ask for your name, contact details or address. It has no login and no adverts,
and its own code sets no cookies and has no analytics (tools that count
and study visits). Streamlit, which provides the hosting and
the software the app is built with, does use cookies and analytics. This app cannot control
those.

### What this app handles
- **Your selections**, such as a budget, town, flat type or size, are sent to the app's
  server to work out charts and estimates. They stay in the server's memory while you use the
  app. The app does not save them to a file or database.
- **Uploads:** there are none.
- **Past sales** shown in the app are official records published on data.gov.sg. They include the
  block and street, but no buyer or seller names.

### The hosting provider
This app runs on Streamlit Community Cloud, which is owned by Snowflake. That service delivers
every page, so it receives technical details such as your IP address (your device's address on the
internet).

We checked the live app on 23 December 2026. This is what the hosting provider used:

| Name | What it is |
|---|---|
| `streamlit_session`, `_streamlit_csrf` | Session and security cookies |
| `proxy-tracking-id` | A 31-day cookie. We could not confirm its purpose |
| `_ga`, `_gid` | Google Analytics cookies, loaded with Google Tag Manager |
| `ajs_anonymous_id` | Segment analytics (cookie and browser storage) |
| `_dd_s` | Datadog monitoring cookie |
| Heap | Analytics script |
| `machineId`, `appSessionId…` | Browser storage used by the hosting page |
| Streamlit status page | Loaded to show service problems |

### Streamlit's software
The app is built with Streamlit. In your browser, that software:
- remembers the display theme and menu state (`stActiveTheme…`, `stSidebarSectionsState…`).
  The Light and Dark buttons save your choice in the same place, so it is still there on your
  next visit. It stays in your browser;
- sends usage statistics to Streamlit through a service called Fivetran
  (`webhooks.fivetran.com`), and stores its settings for this (`stMetricsConfig…`). They include
  a random ID, the address of the page and of the page you came from, and your browser type and
  language. This app's settings turn these statistics off, but they were still sent on the live
  app;
- may set a security cookie, `_streamlit_xsrf`, if the app is run somewhere else. We did not see
  it on the live app.

### Your choices

**This app cannot switch these cookies and analytics off**, so it does not offer a "Decline"
button that would not work. You can block or delete cookies in your browser
settings or with a privacy extension. See
[Streamlit's privacy page](https://streamlit.io/privacy-policy), which links to Snowflake's
Privacy Notice.

Streamlit also shows the app's owner how many people viewed the app. For a public app, recent
viewers appear under random names
([Streamlit documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/app-analytics)).

### The map
Opening the Million-dollar flats page makes your browser load a map
background from CARTO. CARTO therefore receives your IP address and browser details. See
[CARTO's privacy notice](https://carto.com/privacy).

### Links
Links to other websites, such as data.gov.sg, lead to services with their own privacy policies.

### Contact
For questions about this app or this page, contact the author through GitHub:
[github.com/kushalsrisai1-del](https://github.com/kushalsrisai1-del).

### Changes
If the app starts handling data differently, this page and its date will be updated.
""")
