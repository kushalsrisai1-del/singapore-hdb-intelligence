"""Privacy Policy. Every statement was checked against the code or observed in a browser.

If the app starts to store data, adds a login or uses another outside service, update this page
and `notices.COOKIE_NOTICE`.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="HDB Intelligence · Privacy Policy", page_icon="🔒",
                   layout="centered")

st.title("Privacy Policy")
st.caption("Last updated: 23 December 2026")
st.markdown("""
### In short
This app does not ask for your name, contact details or address, and it has no login, adverts or
analytics of its own. The company that hosts it does use analytics cookies, which this app
cannot control.

### What this app handles
- **Your selections**, such as a town, flat type or floor area, are sent to the app's server to
  work out charts and estimates. They stay in the server's memory while you use the app. The app
  does not save them to a file or database.
- **Uploads:** there are none.
- **Past sales** shown in the app are official records published on data.gov.sg. They include the
  block and street, but no buyer or seller names.

### Cookies and browser storage set by the app
| Name | Purpose |
|---|---|
| `_streamlit_xsrf` | Essential security cookie, removed when the browser closes |
| `stActiveTheme…`, `stSidebarSectionsState…` | Browser storage for theme and menu state |

### The hosting provider
This app is made to run on Streamlit Community Cloud, which is owned by Snowflake. If its address
ends in `streamlit.app`, that service delivers every page, so it receives technical details such
as your IP address.

It also sets its own cookies and loads its own analytics around the app. On 23 December 2026 we
checked two other public apps on the same service and saw:
- cookies for sessions and security (`streamlit_session`, `_streamlit_csrf`);
- a 31-day cookie called `proxy-tracking-id`, whose purpose we could not confirm;
- analytics or monitoring from Google Analytics (`_ga`, `_gid`), Segment (`ajs_…`), Heap and
  Datadog (`_dd_s`).

**This app cannot switch these off**, so it does not offer a "Decline" button that would not
work. You can block or delete cookies in your browser settings or with a privacy extension. See
[Streamlit's privacy page](https://streamlit.io/privacy-policy), which links to Snowflake's
Privacy Notice.

Streamlit also shows the app's owner how many people viewed the app. For a public app, recent
viewers appear under random names
([Streamlit documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/app-analytics)).

### The map
Opening the Market dashboard makes your browser load a map background from CARTO. CARTO therefore
receives your IP address and browser details. See
[CARTO's privacy notice](https://carto.com/privacy).

### Links
Links to other websites, such as data.gov.sg, lead to services with their own privacy policies.

### Contact
For questions about this app or this page, contact the author through GitHub:
[github.com/kushalsrisai1-del](https://github.com/kushalsrisai1-del).

### Changes
If the app starts handling data differently, this page and its date will be updated.
""")
