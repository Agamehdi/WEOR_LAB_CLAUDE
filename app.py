"""WEOR Lab - waterflood and EOR research tool. Start with:  streamlit run app.py"""


def main():
    import streamlit as st

    from views import common as U

    st.set_page_config(page_title="WEOR Lab", page_icon="💧", layout="wide", initial_sidebar_state="expanded")
    U.new_page()
    S = st.session_state
    S.setdefault("theme", "dark"); S.setdefault("field", "anticline"); S.setdefault("units", "metric")
    U.V.set_theme(S.theme)
    U.units.set_system(S.units)
    st.markdown(U.css(S.theme), unsafe_allow_html=True)

    from views import data_pages as A, forecast_pages as B, project_pages as C, study_pages as D  # noqa: E402

    C.activate()
    page = lambda f, title, icon, url, **kw: st.Page(f, title=title, icon=f":material/{icon}:", url_path=url, **kw)

    def viewer3d():
        if ready():
            B.viewer()

    def flow3d():
        if ready():
            B.flow()

    def ready():
        if C.status() == "none":
            C.title("Results in 3D", "Saturation, pressure and injected fluids through time")
            st.info("Run the history first.")
            return False
        return True

    project = [page(C.home, "Project", "home", "home", default=True), page(C.geology, "1 · Geological model", "landscape", "model"), page(C.fluids, "2 · PVT and rel perm", "science", "pvt"),
               page(C.wells, "3 · Wells", "oil_barrel", "wells"), page(C.history, "4 · History run", "timeline", "history"), page(C.ensemble, "5 · Ensemble and match", "scatter_plot", "ensemble"),
               page(C.prediction, "6 · Prediction", "play_circle", "prediction"), page(C.results, "7 · Results, comparison", "leaderboard", "results"),
               page(viewer3d, "3D viewer", "view_in_ar", "viewer"), page(flow3d, "Flow diagnostics", "water", "flow")]
    study = [page(A.home, "Study overview", "dashboard", "study"), page(A.geology, "Geological model", "landscape", "study_geology"), page(A.fluids, "Fluids and rock", "science", "study_fluids"),
             page(A.history, "History and analysis", "timeline", "study_history"), page(A.match, "History matching", "tune", "study_match"), page(B.builder, "Build and run", "play_circle", "study_run"),
             page(B.compare, "Compare 30 strategies", "leaderboard", "study_compare"), page(B.viewer, "3D viewer ", "view_in_ar", "study_viewer"), page(B.flow, "Flow diagnostics ", "water", "study_flow"),
             page(D.optimise, "Optimisation and AI", "insights", "optimise"), page(D.uncertainty, "Uncertainty", "stacked_line_chart", "uncertainty")]
    tools = [page(D.screening, "EOR screening", "filter_alt", "screening"), page(D.validation, "Simulator validation", "verified", "validation"), page(D.method, "Methodology", "menu_book", "method"),
             page(D.export, "Export of a study", "download", "export")]
    nav = st.navigation({"My project": project, "Ready-made studies": study, "Tools": tools}, expanded=True)
    U.native_theme(S.theme)          # after the navigation, so that a rerun keeps the open page
    S.scope = "project" if nav.url_path in [p.url_path for p in project] else "study"
    with st.sidebar:
        if S.scope == "project":
            C.pick()
        else:
            names = list(U.FIELDS)
            S.field = st.selectbox("Ready-made field", names, index=names.index(S.field), key="side_field", format_func=lambda x: U.FIELDS[x][1])
        st.segmented_control("Background", ["dark", "print"], key="theme", format_func={"dark": "Dark", "print": "White"}.get, required=True)
        st.segmented_control("Units", ["metric", "field"], key="units", format_func={"metric": "Metric", "field": "Field Units"}.get, required=True)
    nav.run()
    if S.scope == "project":
        C.autosave()


if __name__ == "__main__":        # the parallel workers import this file under another name
    main()
