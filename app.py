"""Aviation Maintenance Records Processor — Streamlit entry point.

Sprint 1: app boots, initializes SQLite, reports Qwen/Ollama status.
Sprint 2: ingestion + OCR for scanned records, AD/ASB/ICA requirement PDFs,
          and Veryon Excel exports.
"""

import hashlib
import os
import uuid
from pathlib import Path

import streamlit as st

import access_control
import applicability
import compliance_engine
import database
import equipment_parser
import excel_export
import field_mapper
import form337_parser
import form_detector
import handwriting_ocr
import inspection_parser
import lexicon
import ocr
import pdf_parser
import pdf_writer
import qwen_client
import templates
import veryon_import

BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "output"
TEMPLATES_DIR = BASE_DIR / "templates"


@st.cache_resource
def bootstrap() -> Path:
    """One-time startup: ensure folders and the database exist."""
    for folder in (UPLOADS_DIR, OUTPUT_DIR, TEMPLATES_DIR):
        folder.mkdir(exist_ok=True)
    return database.init_db()


def save_upload(uploaded_file, subdir: str = "") -> Path:
    """Persist a Streamlit UploadedFile under /uploads and return its path."""
    target_dir = UPLOADS_DIR / subdir if subdir else UPLOADS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    # Use only the basename so a crafted filename can't escape the uploads dir.
    safe_name = Path(uploaded_file.name).name
    target = target_dir / safe_name
    target.write_bytes(uploaded_file.getbuffer())
    return target


# --- Pages ------------------------------------------------------------------

def page_dashboard(db_path: Path) -> None:
    st.title("🛩️ Aviation Maintenance Records Processor")
    st.caption("Local-first OCR and compliance gap analysis — no cloud required.")

    st.subheader("System status")
    col_db, col_qwen = st.columns(2)
    with col_db:
        st.markdown("**Database**")
        (st.success if db_path.exists() else st.error)(
            f"SQLite ready: `{db_path.name}`" if db_path.exists()
            else "Database not initialized."
        )
    with col_qwen:
        st.markdown("**LLM**")
        if not qwen_client.llm_enabled():
            st.info("No-LLM mode — manual entry, keyword matching.")
        else:
            ok, message = qwen_client.is_available()
            (st.success if ok else st.error)(message)

    st.subheader("Loaded data")
    counts = database.table_counts()
    labels = {
        "documents": "Documents", "pages": "Pages",
        "requirements": "Requirements", "veryon_tasks": "Veryon Tasks",
        "compliance": "Compliance Records", "aircraft": "Aircraft",
        "aircraft_types": "Type Libraries", "equipment_items": "Equipment",
        "tail_requirements": "Tail Decisions",
    }
    cols = st.columns(len(counts))
    for col, (table, count) in zip(cols, counts.items(), strict=True):
        col.metric(labels.get(table, table), count)


def page_upload_records() -> None:
    st.title("📄 Upload Scanned Records")
    st.caption("Logbook pages and work orders (JPG / PNG / PDF).")

    files = st.file_uploader(
        "Upload scanned records", type=["jpg", "jpeg", "png", "pdf"],
        accept_multiple_files=True,
    )
    if not files:
        return

    run_ocr = st.checkbox("Run OCR after upload", value=True)
    if not st.button("Process records"):
        return

    for uploaded in files:
        saved = save_upload(uploaded, subdir="records")
        suffix = saved.suffix.lower()

        # Resolve the page images for this upload.
        if suffix == ".pdf":
            with st.spinner(f"Splitting {saved.name} into pages…"):
                page_images = ocr.pdf_to_images(saved, UPLOADS_DIR / "records")
        else:
            page_images = [saved]

        doc_id = database.add_document(
            filename=uploaded.name, stored_path=str(saved),
            file_type=suffix.lstrip("."), category="record",
            page_count=len(page_images),
        )

        st.markdown(f"### {uploaded.name} — {len(page_images)} page(s)")
        for page_no, image_path in enumerate(page_images, start=1):
            cols = st.columns([1, 2])
            with cols[0]:
                st.image(str(image_path), caption=f"Page {page_no}",
                         use_container_width=True)

            text = None
            if run_ocr:
                with st.spinner(f"OCR page {page_no}…"):
                    try:
                        text = ocr.ocr_page(image_path)
                    except Exception as exc:  # surface, don't crash the run
                        st.error(f"OCR failed on page {page_no}: {exc}")

            page_id = database.add_page(
                document_id=doc_id, page_number=page_no,
                source_file=uploaded.name, extracted_text=text,
            )
            with cols[1]:
                if text:
                    st.text_area(
                        f"Extracted text (page {page_no})", text, height=200,
                        key=f"text_{page_id}",
                    )
                elif run_ocr:
                    st.warning("No text extracted.")
                else:
                    st.info("Stored without OCR.")

    st.success("Records processed and stored.")


def _current_requirements_table() -> None:
    reqs = [dict(r) for r in database.fetch_all("requirements")]
    st.subheader(f"Current requirements ({len(reqs)})")
    if reqs:
        st.dataframe(
            [{k: r.get(k) for k in
              ("doc_number", "req_type", "description", "interval",
               "applicability")} for r in reqs],
            use_container_width=True)


def _manual_requirements() -> None:
    """No-LLM requirement entry: read a PDF for reference, type rows in."""
    st.title("📋 Requirements (AD / ASB / ICA) — manual entry")
    st.caption("No-LLM mode: upload a PDF to read it, then add requirements by "
               "hand. Duplicates are skipped automatically.")

    pdf = st.file_uploader("Reference PDF (optional)", type=["pdf"])
    if pdf:
        saved = save_upload(pdf, subdir="requirements")
        with st.spinner("Extracting text…"):
            text = pdf_parser.extract_text(saved)
        st.text_area("Extracted text (read-only reference)",
                     text or "(no extractable text)", height=220)

    with st.form("add_requirement", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        doc_number = c1.text_input("Doc number", placeholder="AD 2021-12-05")
        req_type = c2.selectbox("Type", [
            "AD", "ASB", "ICA", "Scheduled Inspection",
            "Airworthiness Limitation", "Other"])
        interval = c3.text_input("Interval", placeholder="100 hrs / one-time")
        description = st.text_input("Description (required)")
        applicability = st.text_input("Applicability")
        action = st.text_input("Required action")
        if st.form_submit_button("Add requirement", type="primary"):
            if not description.strip():
                st.error("Description is required.")
            else:
                new_id = database.add_requirement(
                    doc_number.strip() or None, req_type, description.strip(),
                    interval=interval.strip() or None,
                    applicability=applicability.strip() or None,
                    required_action=action.strip() or None,
                    source_file=(pdf.name if pdf else "manual"))
                st.success("Requirement added." if new_id
                           else "Duplicate — skipped.")

    _current_requirements_table()


def page_upload_requirements() -> None:
    if not qwen_client.llm_enabled():
        _manual_requirements()
        return

    st.title("📋 Upload Requirements (AD / ASB / ICA)")
    st.caption("Regulatory PDFs are parsed into structured requirements.")

    files = st.file_uploader(
        "Upload requirement documents", type=["pdf"],
        accept_multiple_files=True,
    )
    if not files or not st.button("Parse requirements"):
        return

    for uploaded in files:
        saved = save_upload(uploaded, subdir="requirements")
        with st.spinner(f"Extracting text from {saved.name}…"):
            text = pdf_parser.extract_text(saved)
        if not text.strip():
            st.warning(f"No extractable text in {saved.name} (scanned PDF?).")
            continue

        with st.spinner("Asking Qwen to structure requirements…"):
            try:
                requirements = pdf_parser.extract_requirements(text)
            except Exception as exc:
                st.error(f"Requirement extraction failed: {exc}")
                continue

        added, skipped = 0, 0
        for req in requirements:
            new_id = database.add_requirement(
                doc_number=req.get("doc_number"),
                req_type=req.get("req_type"),
                description=req.get("description"),
                interval=req.get("interval"),
                applicability=req.get("applicability"),
                required_action=req.get("required_action"),
                source_file=uploaded.name,
            )
            if new_id:
                added += 1
            else:
                skipped += 1

        st.markdown(f"### {uploaded.name}")
        st.write(f"Parsed {len(requirements)} requirement(s): "
                 f"**{added} added**, {skipped} duplicate(s) skipped.")
        if requirements:
            st.dataframe(requirements, use_container_width=True)


def page_upload_veryon() -> None:
    st.title("📊 Upload Veryon Export")
    st.caption("Excel export of tasks already built in Veryon.")

    uploaded = st.file_uploader("Upload Veryon Excel", type=["xlsx", "xls"])
    if not uploaded or not st.button("Import tasks"):
        return

    saved = save_upload(uploaded, subdir="veryon")
    database.add_document(
        filename=uploaded.name, stored_path=str(saved),
        file_type=saved.suffix.lstrip("."), category="veryon",
    )
    with st.spinner("Importing Veryon tasks…"):
        try:
            summary = veryon_import.import_excel(saved)
        except Exception as exc:
            st.error(f"Import failed: {exc}")
            return

    st.success(f"Imported {summary['imported']} of {summary['total_rows']} rows.")
    st.markdown("**Resolved column mapping**")
    st.json(summary["column_map"])


def _first_page_image(saved: Path) -> Path:
    """Return an image path for a saved upload (rasterize PDF first page)."""
    if saved.suffix.lower() == ".pdf":
        return ocr.pdf_to_images(saved, UPLOADS_DIR / "forms")[0]
    return saved


def page_reconstruct() -> None:
    st.title("🧩 Reconstruct Form")
    st.caption("Detect the form type, OCR each field box, map to a template, "
               "and export a filled PDF.")

    uploaded = st.file_uploader(
        "Upload one scanned form", type=["jpg", "jpeg", "png", "pdf"])
    if uploaded and st.button("Analyze form"):
        saved = save_upload(uploaded, subdir="forms")
        with st.spinner("Reading and analyzing the form…"):
            image_path = _first_page_image(saved)
            full_text = ocr.ocr_page(image_path)
            classification = form_detector.classify_form_type(full_text)
            boxes = form_detector.detect_boxes(image_path)
            boxes = form_detector.ocr_boxes(image_path, boxes)
            annotated = form_detector.annotate_image(
                image_path, boxes,
                OUTPUT_DIR / f"annotated_{Path(image_path).stem}.png")
        st.session_state["recon"] = {
            "image_path": str(image_path),
            "annotated": str(annotated),
            "classification": classification,
            "boxes": boxes,
        }
        st.session_state.pop("recon_mappings", None)

    recon = st.session_state.get("recon")
    if not recon:
        return

    # --- US 3.1: detected type + manual override -----------------------------
    cls = recon["classification"]
    st.subheader("Detected form type")
    st.write(f"**{cls['form_type']}**  ·  confidence {cls['confidence']:.0%}")

    known = [t["form_type"] for t in templates.list_templates()]
    options = known + (["Unknown"] if "Unknown" not in known else [])
    # Only pre-select a template when the classifier matched an exact saved
    # name; otherwise default to Unknown so an unrelated template is never
    # applied (and exported) silently for a new/renamed form.
    default = cls["form_type"] if cls["form_type"] in options else "Unknown"
    chosen = st.selectbox(
        "Confirm or override form type", options or ["Unknown"],
        index=(options.index(default) if default in options else 0))

    # --- US 3.2: annotated boxes --------------------------------------------
    st.subheader(f"Detected boxes ({len(recon['boxes'])})")
    st.image(recon["annotated"], use_container_width=True)

    # --- Field-box review: flag boxes the handwriting engine read with low
    # confidence, and let a human correct them before they flow into mapping.
    boxes = recon["boxes"]
    has_conf = any(b.get("confidence") is not None for b in boxes)
    if has_conf:
        st.subheader("Field box readings — review uncertain ones")
        threshold = st.slider(
            "Review threshold", 0.0, 1.0, 0.6, 0.05, key="recon_thresh",
            help="Boxes read below this confidence are flagged for you to "
                 "verify before the form is mapped and exported.")
        flagged = [b["id"] for b in boxes
                   if b.get("confidence") is not None
                   and b["confidence"] < threshold]
        if flagged:
            st.warning(
                f"⚠️ {len(flagged)} field box(es) read below "
                f"{threshold:.0%} — verify box(es) {flagged} below before "
                "mapping. Edits here flow into the field mapping.")
        else:
            st.success("✅ All field boxes read above the review threshold.")

        review_rows = [{
            "id": b["id"],
            "review": "⚠️" if b["id"] in flagged else "",
            "text": b.get("text", ""),
            "confidence": (round(b["confidence"], 2)
                           if b.get("confidence") is not None else None),
        } for b in boxes]
        edited_boxes = st.data_editor(
            review_rows, use_container_width=True, num_rows="fixed",
            hide_index=True, disabled=["id", "review", "confidence"],
            key="box_review_editor")
        # Write any corrected text back so mapping uses the reviewed values.
        corrected = {r["id"]: r.get("text", "") for r in list(edited_boxes)}
        for b in boxes:
            if b["id"] in corrected:
                b["text"] = corrected[b["id"]]
        recon["boxes"] = boxes
        st.session_state["recon"] = recon

    template = templates.load_template(chosen) if chosen != "Unknown" else None
    if template is None:
        st.warning(
            f"No template for '{chosen}'. Build one in the Template Builder "
            "(Sprint 5) to enable field mapping and PDF output.")
        return

    # --- US 3.3: map boxes -> fields, editable -------------------------------
    if st.button("Map boxes to fields"):
        with st.spinner("Mapping fields with Qwen…"):
            st.session_state["recon_mappings"] = \
                field_mapper.map_boxes_to_fields(recon["boxes"], template)

    mappings = st.session_state.get("recon_mappings")
    if mappings:
        st.subheader("Field mapping (edit before export)")
        edited = st.data_editor(
            mappings, use_container_width=True, num_rows="fixed",
            key="mapping_editor")
        # st.data_editor returns the same container type it was given.
        edited = list(edited) if not isinstance(edited, list) else edited

        # --- US 3.4: generate filled PDF ------------------------------------
        if st.button("Generate filled PDF"):
            field_mapper.save_corrections(chosen, edited)
            values = field_mapper.mappings_to_values(edited)
            out_pdf = OUTPUT_DIR / f"{templates.slugify(chosen)}_filled.pdf"
            with st.spinner("Building PDF…"):
                pdf_writer.fill_pdf(template, values, out_pdf, base_dir=BASE_DIR)
            st.success("Filled PDF generated.")
            st.download_button(
                "⬇️ Download filled PDF", data=out_pdf.read_bytes(),
                file_name=out_pdf.name, mime="application/pdf")


def _evidence_image(page) -> Path | None:
    """Locate the on-disk image for a record page, for the QA evidence pane.

    Plain image uploads are their own evidence; PDF uploads were rasterized
    at OCR time to `<stem>_pageNNN.png` next to the stored PDF. If the
    rasterized page is missing (e.g. uploads folder was moved), it is
    re-rendered once from the stored PDF.
    """
    if page is None:
        return None
    docs = {d["id"]: dict(d) for d in database.fetch_all("documents")}
    doc = docs.get(page["document_id"])
    if not doc:
        return None
    stored = Path(doc["stored_path"])
    if stored.suffix.lower() != ".pdf":
        return stored if stored.exists() else None
    candidate = stored.parent / f"{stored.stem}_page{page['page_number']:03d}.png"
    if candidate.exists():
        return candidate
    if stored.exists():
        try:
            ocr.pdf_to_images(stored, stored.parent)
        except Exception:
            return None
        if candidate.exists():
            return candidate
    return None


def page_gap_analysis() -> None:
    st.title("📑 Compliance Gap Analysis")
    st.caption("Match records to requirements, compare against Veryon, and "
               "export a gap report.")

    # Active aircraft drives applicability filtering of generic inspections.
    fleet = [dict(a) for a in database.fetch_all("aircraft")]
    aircraft = None
    if fleet:
        tail = st.selectbox(
            "Active aircraft (for applicability)",
            ["(none)"] + [a["tail_number"] for a in fleet])
        aircraft = next((a for a in fleet if a["tail_number"] == tail), None)
    else:
        st.caption("Add an Aircraft Profile to filter inspections by "
                   "applicability.")

    # --- US 4.1: match records to requirements ------------------------------
    st.subheader("1 · Match records to requirements")
    if st.button("Run compliance matching"):
        with st.spinner("Pre-filtering and confirming matches with Qwen…"):
            st.session_state["match_summary"] = compliance_engine.run_matching()

    summary = st.session_state.get("match_summary")
    if summary:
        cols = st.columns(3)
        cols[0].metric("Complied", summary["complied"])
        cols[1].metric("Needs Review", summary["needs_review"])
        cols[2].metric("Outstanding", summary["outstanding"])

        report = [dict(r) for r in database.compliance_report()]
        # Annotate each requirement with applicability for the active aircraft:
        # hardcard-confirmed equipment feeds the matching, and any decision a
        # human stored during onboarding overrides the automatic verdict.
        # Requirements that live in a DIFFERENT type/tail library are marked
        # not applicable outright — another model's inspections must never
        # leak into this tail's report just because their applicability text
        # is generic.
        reqs = database.fetch_all("requirements")
        if aircraft:
            profile = _profile_with_equipment(aircraft)
            in_scope = {r["id"]
                        for r in database.requirements_for_aircraft(aircraft)}
            verdicts = {}
            for req in reqs:
                if req["id"] in in_scope:
                    verdicts[req["id"]] = applicability.evaluate(
                        req["applicability"], profile)
                else:
                    verdicts[req["id"]] = (
                        applicability.NOT_APPLICABLE,
                        "belongs to another type/tail's requirement library")
            for r in database.tail_requirement_report(aircraft["id"]):
                verdicts[r["requirement_id"]] = (
                    r["applicability"],
                    f"{r['reason'] or ''} ({r['decided_by']})".strip())
        else:
            verdicts = applicability.evaluate_all(reqs, None)
        for row in report:
            status, reason = verdicts.get(row["requirement_id"],
                                          (applicability.REVIEW, ""))
            row["applicability"] = status
            row["applicability_reason"] = reason

        if aircraft:
            counts = {"applies": 0, "review": 0, "not_applicable": 0}
            for row in report:
                counts[row["applicability"]] = counts.get(
                    row["applicability"], 0) + 1
            acols = st.columns(3)
            acols[0].metric("Applies", counts["applies"])
            acols[1].metric("Review", counts["review"])
            acols[2].metric("Not applicable", counts["not_applicable"])
            show_na = st.checkbox("Show not-applicable items", value=False)
            if not show_na:
                report = [r for r in report
                          if r["applicability"] != applicability.NOT_APPLICABLE]

        if report:
            st.dataframe(report, use_container_width=True)

    # --- Evidence QA: see the source scan behind each interpretation --------
    if summary:
        st.subheader("1b · Evidence QA review")
        st.caption("Pick a match and judge it against the actual scanned "
                   "page. Verdicts are remembered: a confirmed match is "
                   "pinned as complied, a rejected one is never proposed "
                   "again.")
        report_rows = [dict(r) for r in database.compliance_report()]
        evidenced = [r for r in report_rows if r.get("page_id")]
        if not evidenced:
            st.info("No requirement is currently matched to a record page — "
                    "run matching first.")
        else:
            feedback = database.match_feedback_map()
            def _qa_label(r):
                mark = {"confirmed": "✅", "rejected": "❌"}.get(
                    feedback.get((r["requirement_id"], r["page_id"])), "•")
                return (f"{mark} {r['doc_number'] or '(no ref)'} — "
                        f"{(r['description'] or '')[:60]} "
                        f"[{r['status']}, {r['confidence'] or 0:.0%}]")
            pick = st.selectbox("Match to review", evidenced,
                                format_func=_qa_label, key="qa_pick")
            page = database.page_row(pick["page_id"])
            left, right = st.columns([3, 2])
            with left:
                img = _evidence_image(page) if page else None
                if img is not None:
                    st.image(str(img),
                             caption=f"{pick['record_source']} — page "
                                     f"{pick['page_number']}",
                             use_column_width=True)
                else:
                    st.warning("Source image not found on disk; showing the "
                               "extracted text instead.")
                if page is not None and st.toggle("Show extracted text",
                                                  key="qa_text"):
                    st.code(page["extracted_text"] or "(no text)",
                            language=None)
            with right:
                st.markdown(
                    f"**Requirement** `{pick['doc_number'] or '—'}` "
                    f"({pick['req_type'] or '—'})\n\n"
                    f"{pick['description'] or ''}\n\n"
                    f"**Interval:** {pick['interval'] or '—'}\n\n"
                    f"**Interpreted:** {pick['status']} at "
                    f"{pick['confidence'] or 0:.0%}"
                    + (f", date {pick['compliance_date']}"
                       if pick['compliance_date'] else "")
                    + (f", {pick['compliance_hours']} hrs"
                       if pick['compliance_hours'] else "")
                    + (f"\n\n*{pick['notes']}*" if pick['notes'] else ""))
                verdict = feedback.get(
                    (pick["requirement_id"], pick["page_id"]))
                if verdict:
                    st.caption(f"Current QA verdict: **{verdict}**")
                b1, b2 = st.columns(2)
                if b1.button("✅ Confirm match", key="qa_yes"):
                    database.record_match_feedback(
                        pick["requirement_id"], pick["page_id"], "confirmed")
                    st.success("Confirmed — this pairing is pinned as "
                               "complied on every future matching run.")
                if b2.button("❌ Reject match", key="qa_no"):
                    database.record_match_feedback(
                        pick["requirement_id"], pick["page_id"], "rejected")
                    st.success("Rejected — this pairing will never be "
                               "proposed again. Re-run matching to pick the "
                               "next-best candidate.")

    # --- US 4.2: compare against Veryon -------------------------------------
    st.subheader("2 · Compare against Veryon export")
    if st.button("Compare to Veryon"):
        st.session_state["veryon_gap"] = compliance_engine.compare_to_veryon()

    gap = st.session_state.get("veryon_gap")
    if gap:
        cat = st.radio(
            "Category", ["matched", "missing_in_veryon", "missing_in_records"],
            format_func=lambda k: {
                "matched": f"Matched ({len(gap['matched'])})",
                "missing_in_veryon":
                    f"Missing from Veryon ({len(gap['missing_in_veryon'])})",
                "missing_in_records":
                    f"Missing from records ({len(gap['missing_in_records'])})",
            }[k], horizontal=True)
        st.dataframe(gap[cat] or [{"info": "none"}], use_container_width=True)

    # --- US 4.3: export gap report to Excel ---------------------------------
    st.subheader("3 · Export gap report")
    tail = st.text_input("Aircraft tail number", placeholder="e.g. N109SP")
    if st.button("Generate Excel gap report"):
        with st.spinner("Building workbook…"):
            out_xlsx = excel_export.build_gap_report(tail, OUTPUT_DIR)
        st.success(f"Report generated: {out_xlsx.name}")
        st.download_button(
            "⬇️ Download gap report", data=out_xlsx.read_bytes(),
            file_name=out_xlsx.name,
            mime="application/vnd.openxmlformats-officedocument."
                 "spreadsheetml.sheet")


@st.cache_data(show_spinner=False)
def _grid_preview(pdf_path: str, mtime: float, spacing: int = 50) -> str | None:
    """Render a blank PDF's first page with a labeled point grid as a coordinate
    aid. Guarded — returns None on any failure so the builder never breaks."""
    try:
        import cv2
        from pypdf import PdfReader

        image_path = ocr.pdf_to_images(pdf_path, UPLOADS_DIR / "templates")[0]
        img = cv2.imread(str(image_path))
        if img is None:
            return None
        h, w = img.shape[:2]
        media = PdfReader(pdf_path).pages[0].mediabox
        w_pts, h_pts = float(media.width), float(media.height)
        sx, sy = w / w_pts, h / h_pts  # pixels per point

        x = 0
        while x <= w_pts:
            px = int(x * sx)
            cv2.line(img, (px, 0), (px, h), (200, 200, 200), 1)
            cv2.putText(img, str(x), (px + 2, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
            x += spacing
        y = 0
        while y <= h_pts:
            py = h - int(y * sy)  # PDF y is from the bottom
            cv2.line(img, (0, py), (w, py), (200, 200, 200), 1)
            cv2.putText(img, str(y), (2, py - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
            y += spacing
        out = OUTPUT_DIR / f"grid_{Path(image_path).stem}.png"
        cv2.imwrite(str(out), img)
        return str(out)
    except Exception:
        return None


def _clean_fields(rows) -> list[dict]:
    """Coerce edited table rows into clean field dicts; drop unnamed rows."""
    if not isinstance(rows, list):
        rows = rows.to_dict("records")  # pandas DataFrame fallback
    fields = []
    for r in rows:
        name = str(r.get("name") or "").strip()
        if not name:
            continue
        try:
            x = float(r.get("x") or 0)
        except (TypeError, ValueError):
            x = 0.0
        try:
            y = float(r.get("y") or 0)
        except (TypeError, ValueError):
            y = 0.0
        try:
            page = int(float(r.get("page") or 0))
        except (TypeError, ValueError):
            page = 0
        fields.append({"name": name, "x": x, "y": y, "page": page})
    return fields


def page_template_builder() -> None:
    st.title("🗂️ Template Builder")
    st.caption("Map a form's fields once; reused on every future scan. "
               "Coordinates are PDF points from the bottom-left corner.")

    existing = [t["form_type"] for t in templates.list_templates()]
    choice = st.selectbox("Template", ["➕ New template"] + existing)
    is_new = choice == "➕ New template"
    current = None if is_new else templates.load_template(choice)
    state_key = "new" if is_new else templates.slugify(choice)

    # Metadata. Keyed by selection so switching templates reloads cleanly.
    form_type = st.text_input(
        "Form type (required)",
        value="" if is_new else (current.get("form_type") or ""),
        key=f"ft_{state_key}")
    aircraft_type = st.text_input(
        "Aircraft type",
        value="" if is_new else (current.get("aircraft_type") or ""),
        key=f"at_{state_key}")

    # Optional blank PDF template + coordinate-grid aid.
    st.markdown("**Blank PDF template** (optional — without one, output is a "
                "plain page using your coordinates)")
    pdf_upload = st.file_uploader("Upload blank form PDF", type=["pdf"],
                                  key=f"pdf_{state_key}")
    pdf_rel = current.get("pdf_template") if current else None
    if pdf_upload and form_type.strip():
        slug = templates.slugify(form_type)
        saved_pdf = templates.TEMPLATES_DIR / f"{slug}.pdf"
        saved_pdf.write_bytes(pdf_upload.getbuffer())
        pdf_rel = f"templates/{slug}.pdf"

    pdf_abs = (BASE_DIR / pdf_rel) if pdf_rel else None
    if pdf_abs and pdf_abs.exists():
        grid = _grid_preview(str(pdf_abs), pdf_abs.stat().st_mtime)
        if grid:
            st.image(grid, caption="Read x/y in points off the grid",
                     use_container_width=True)
        else:
            st.info("Preview unavailable; enter coordinates from a PDF viewer.")

    # Field map table — built-in editor, add/remove rows freely.
    st.markdown("**Fields**")
    seed = (current.get("fields") if current else None) or \
        [{"name": "", "x": 0, "y": 0, "page": 0}]
    edited = st.data_editor(
        seed, num_rows="dynamic", use_container_width=True,
        key=f"fields_{state_key}",
        column_config={
            "name": st.column_config.TextColumn("Field name"),
            "x": st.column_config.NumberColumn("X (pts)"),
            "y": st.column_config.NumberColumn("Y (pts)"),
            "page": st.column_config.NumberColumn("Page", min_value=0, step=1),
        })

    col_save, col_delete = st.columns([3, 1])
    with col_save:
        if st.button("Save template", type="primary"):
            if not form_type.strip():
                st.error("Form type is required.")
            else:
                template = {"form_type": form_type.strip(),
                            "aircraft_type": aircraft_type.strip() or None,
                            "fields": _clean_fields(edited)}
                if pdf_rel:
                    template["pdf_template"] = pdf_rel
                path = templates.save_template(template)
                st.success(f"Saved {path.name} "
                           f"({len(template['fields'])} field(s)).")
    with col_delete:
        if not is_new:
            confirm = st.checkbox("Confirm", key=f"del_{state_key}")
            if st.button("Delete", disabled=not confirm):
                templates.delete_template(choice)
                st.warning(f"Deleted '{choice}'. Reselect a template.")
                st.rerun()


def page_upload_inspections() -> None:
    st.title("🗓️ Scheduled Inspections (MM Ch 4/5)")
    st.caption("Upload OEM maintenance-manual chapters with inspection schedule "
               "tables. Tables are read directly — no OCR or LLM. Review the "
               "applicability column carefully before saving.")

    uploaded = st.file_uploader("Upload maintenance manual PDF(s)",
                                type=["pdf"], accept_multiple_files=True)
    if uploaded and st.button("Extract inspection tables"):
        all_rows = []
        for f in uploaded:
            saved = save_upload(f, subdir="inspections")
            with st.spinner(f"Reading {f.name}…"):
                try:
                    rows = inspection_parser.parse_inspections(saved)
                except Exception as exc:
                    st.error(f"Extraction failed for {f.name}: {exc}")
                    rows = []
            for r in rows:
                r["req_type"] = "Scheduled Inspection"
                r["source_file"] = f.name
            st.write(f"• {f.name}: {len(rows)} task(s)")
            all_rows.extend(rows)
        if not all_rows:
            st.warning("No inspection tables detected. Confirm the PDFs are "
                       "digital (selectable text), not scans.")
        else:
            st.session_state["insp_rows"] = all_rows

    rows = st.session_state.get("insp_rows")
    if not rows:
        return

    st.subheader(f"Review {len(rows)} extracted task(s)")
    st.caption("Fix any mis-read columns, set the type, and delete rows that "
               "aren't inspections. Applicability is captured verbatim from the "
               "manual — keep the serial/part/optional-equipment conditions.")
    edited = st.data_editor(
        rows, num_rows="dynamic", use_container_width=True, key="insp_editor",
        column_config={
            "doc_number": st.column_config.TextColumn("Task / Item"),
            "description": st.column_config.TextColumn("Description", width="large"),
            "interval": st.column_config.TextColumn("Interval"),
            "applicability": st.column_config.TextColumn(
                "Applicability", width="large"),
            "req_type": st.column_config.SelectboxColumn(
                "Type", options=["Scheduled Inspection",
                                 "Airworthiness Limitation"]),
            "source_file": st.column_config.TextColumn("Source", disabled=True),
            "source_page": st.column_config.NumberColumn("Pg", disabled=True),
        })

    # File the inspections into a model's requirement library so every tail of
    # that type (current and future) inherits them during onboarding.
    types = [dict(t) for t in database.fetch_all("aircraft_types")]
    type_names = {t["id"]: f"{t.get('manufacturer') or ''} {t['model']}".strip()
                  for t in types}
    type_choice = st.selectbox(
        "Save into type library",
        ["(no type — applies to all aircraft)"] + list(type_names.values()),
        help="Pick the model these manual chapters belong to. Type libraries "
             "are created on the Onboard Aircraft page.")
    type_id = next((tid for tid, name in type_names.items()
                    if name == type_choice), None)

    if st.button("Save inspections", type="primary"):
        records = list(edited) if isinstance(edited, list) else \
            edited.to_dict("records")
        added, skipped = 0, 0
        for r in records:
            desc = str(r.get("description") or "").strip()
            if not desc:
                continue
            new_id = database.add_requirement(
                doc_number=(str(r.get("doc_number")).strip()
                            if r.get("doc_number") else None),
                req_type=r.get("req_type") or "Scheduled Inspection",
                description=desc,
                interval=(str(r.get("interval")).strip()
                          if r.get("interval") else None),
                applicability=(str(r.get("applicability")).strip()
                               if r.get("applicability") else None),
                source_file=r.get("source_file") or "inspections",
                aircraft_type_id=type_id)
            added += 1 if new_id else 0
            skipped += 0 if new_id else 1
        st.success(f"Saved {added} inspection(s); {skipped} duplicate(s) "
                   "skipped.")
        st.session_state.pop("insp_rows", None)


def page_aircraft_profile() -> None:
    st.title("✈️ Aircraft Profile")
    st.caption("The configuration that decides which generic manual inspections "
               "actually apply to this tail — serial number, optional equipment, "
               "and installed part numbers.")

    existing = [dict(a) for a in database.fetch_all("aircraft")]
    tails = [a["tail_number"] for a in existing]
    choice = st.selectbox("Aircraft", ["➕ New aircraft"] + tails)
    current = next((a for a in existing if a["tail_number"] == choice), None)
    key = "new" if current is None else choice

    tail = st.text_input("Tail number (required)",
                         value=(current["tail_number"] if current else ""),
                         key=f"tail_{key}")
    c1, c2 = st.columns(2)
    serial = c1.text_input("Serial number",
                           value=(current["serial_number"] if current else "") or "",
                           key=f"sn_{key}")
    model = c2.text_input("Model", value=(current["model"] if current else "") or "",
                          key=f"model_{key}")
    optional = st.text_area(
        "Installed optional equipment (one per line)",
        value=(current["optional_equipment"] if current else "") or "",
        key=f"opt_{key}",
        help="e.g. emergency float kit, wire strike protection, HTAWS")
    parts = st.text_area(
        "Installed part numbers (one per line)",
        value=(current["installed_parts"] if current else "") or "",
        key=f"parts_{key}")
    notes = st.text_input("Notes", value=(current["notes"] if current else "") or "",
                          key=f"notes_{key}")

    if st.button("Save aircraft", type="primary"):
        if not tail.strip():
            st.error("Tail number is required.")
        else:
            database.save_aircraft(
                tail.strip(), serial.strip() or None, model.strip() or None,
                optional.strip() or None, parts.strip() or None,
                notes.strip() or None)
            st.success(f"Saved configuration for {tail.strip()}.")

    st.info("Next: open **Onboard Aircraft** to link this tail to its type's "
            "requirement library, confirm installed equipment from hardcards, "
            "pull ICA inspections out of its 337s, and build the per-tail "
            "requirement list.")


def _profile_with_equipment(aircraft: dict) -> dict:
    """The aircraft profile with hardcard-confirmed equipment merged into the
    free-text fields that applicability matching reads, so equipment-conditional
    inspections cross-reference what is actually installed on the tail."""
    rows = database.equipment_for(aircraft["id"])
    if not rows:
        return aircraft
    merged = dict(aircraft)
    names = [r["name"] for r in rows if r["name"]]
    parts = [r["part_number"] for r in rows if r["part_number"]]
    merged["optional_equipment"] = "\n".join(
        filter(None, [merged.get("optional_equipment") or "", *names]))
    merged["installed_parts"] = "\n".join(
        filter(None, [merged.get("installed_parts") or "", *parts]))
    return merged


def _editor_records(edited) -> list[dict]:
    """Normalize st.data_editor output (list or DataFrame) to row dicts."""
    return list(edited) if isinstance(edited, list) else edited.to_dict("records")


def page_onboard_aircraft() -> None:
    st.title("🛫 Onboard Aircraft")
    st.caption("Inherit the type's requirement library, cross-reference "
               "equipment-conditional inspections against uploaded hardcards, "
               "derive ICA inspections from 337s, and store the per-tail "
               "decisions — so each new tail is a review, not a rebuild.")

    fleet = [dict(a) for a in database.fetch_all("aircraft")]
    if not fleet:
        st.warning("No aircraft yet — create the tail on the "
                   "**Aircraft Profile** page first.")
        return
    tail = st.selectbox("Aircraft", [a["tail_number"] for a in fleet])
    aircraft = next(a for a in fleet if a["tail_number"] == tail)

    # --- 1 · Type library link ----------------------------------------------
    st.subheader("1 · Type library")
    types = {t["id"]: dict(t) for t in database.fetch_all("aircraft_types")}
    linked = types.get(aircraft.get("aircraft_type_id"))
    if linked:
        st.success(f"Linked to type library: "
                   f"**{linked.get('manufacturer') or ''} {linked['model']}**"
                   .strip())
    else:
        st.caption("Link this tail to its model so it inherits every "
                   "requirement already built for that type.")
    c1, c2 = st.columns(2)
    manufacturer = c1.text_input(
        "Manufacturer", value=(linked or {}).get("manufacturer") or "",
        key=f"ob_mfr_{tail}")
    model = c2.text_input(
        "Model", value=(linked or {}).get("model") or aircraft.get("model") or "",
        key=f"ob_model_{tail}")
    if st.button("Link to type library") and model.strip():
        type_id = database.get_or_create_aircraft_type(
            model.strip(), manufacturer.strip() or None)
        database.save_aircraft(
            aircraft["tail_number"], aircraft.get("serial_number"),
            aircraft.get("model") or model.strip(),
            aircraft.get("optional_equipment"), aircraft.get("installed_parts"),
            aircraft.get("notes"), aircraft_type_id=type_id)
        aircraft["aircraft_type_id"] = type_id
        st.success(f"{tail} linked — requirements saved for this type now "
                   "flow to every tail of it.")

    # --- 2 · Hardcards -> installed equipment --------------------------------
    st.subheader("2 · Installed equipment (from hardcards)")
    st.caption("Upload the tail's hardcards / equipment list. Confirmed items "
               "are what optional-equipment-conditional inspections "
               "cross-reference during applicability.")
    existing_eq = [dict(r) for r in database.equipment_for(aircraft["id"])]
    if existing_eq:
        st.dataframe(
            [{"name": r["name"], "part number": r["part_number"],
              "source": r["source_file"] or r["source"]} for r in existing_eq],
            use_container_width=True, hide_index=True)
        rm = st.multiselect(
            "Remove mis-read items",
            options=[r["id"] for r in existing_eq],
            format_func=lambda i: next(
                f"{r['name'] or ''} {r['part_number'] or ''}".strip()
                for r in existing_eq if r["id"] == i),
            key=f"ob_rm_{tail}")
        if rm and st.button("Remove selected"):
            for item_id in rm:
                database.delete_equipment_item(item_id)
            st.rerun()

    cards = st.file_uploader("Upload hardcard scan(s)",
                             type=["pdf", "jpg", "jpeg", "png"],
                             accept_multiple_files=True, key=f"ob_hc_{tail}")
    if cards and st.button("Read hardcards"):
        candidates = []
        for f in cards:
            saved = save_upload(f, subdir="hardcards")
            with st.spinner(f"OCR-ing {f.name}…"):
                try:
                    _, parts = equipment_parser.ocr_equipment_list(
                        saved, UPLOADS_DIR / "hardcards")
                except Exception as exc:
                    st.error(f"Could not read {f.name}: {exc}")
                    parts = []
            candidates += [{"name": "", "part_number": p, "source_file": f.name}
                           for p in parts]
        st.session_state[f"ob_eq_{tail}"] = candidates
        if not candidates:
            st.warning("No part-number candidates found — add rows by hand "
                       "below.")

    eq_rows = st.session_state.get(f"ob_eq_{tail}")
    if eq_rows is not None:
        st.caption("Review the candidates (OCR of scanned cards is "
                   "best-effort): name the items, fix part numbers, delete "
                   "noise rows.")
        edited = st.data_editor(
            eq_rows, num_rows="dynamic", use_container_width=True,
            key=f"ob_eq_edit_{tail}",
            column_config={
                "name": st.column_config.TextColumn("Equipment / kit name"),
                "part_number": st.column_config.TextColumn("Part number"),
                "source_file": st.column_config.TextColumn(
                    "Source", disabled=True),
            })
        if st.button("Save installed equipment", type="primary"):
            rows = _editor_records(edited)
            by_src: dict = {}
            for r in rows:
                by_src.setdefault(r.get("source_file") or "manual", []).append(r)
            added = sum(
                database.save_equipment_items(
                    aircraft["id"], items,
                    source="hardcard" if src != "manual" else "manual",
                    source_file=None if src == "manual" else src)
                for src, items in by_src.items())
            st.success(f"Saved {added} new equipment item(s) for {tail}.")
            st.session_state.pop(f"ob_eq_{tail}", None)
            st.rerun()

    # --- 3 · 337s -> tail-specific ICA inspections ---------------------------
    st.subheader("3 · Inspections from this tail's 337s (ICA)")
    st.caption("Alterations bring their own recurring inspections under "
               "Instructions for Continued Airworthiness. Upload the tail's "
               "337s; the ICA section is parsed into requirements filed "
               "against this tail with the 337 as the reference.")
    forms = st.file_uploader("Upload Form 337(s)",
                             type=["pdf", "jpg", "jpeg", "png"],
                             accept_multiple_files=True, key=f"ob_337_{tail}")
    if forms and st.button("Extract ICA inspections"):
        found = []
        for f in forms:
            saved = save_upload(f, subdir="form337")
            with st.spinner(f"Reading {f.name}…"):
                try:
                    res = form337_parser.parse_337_file(
                        saved, UPLOADS_DIR / "form337")
                except Exception as exc:
                    st.error(f"Could not read {f.name}: {exc}")
                    continue
            # find_tail_number() returns uppercase; the profile's tail is
            # user-entered, so compare case-insensitively.
            if (res["tail_number"]
                    and res["tail_number"].upper() != tail.strip().upper()):
                st.warning(f"⚠️ {f.name} appears to be for "
                           f"**{res['tail_number']}**, not {tail} — its rows "
                           "are excluded. Switch the active aircraft to save "
                           "them.")
                continue
            if not res["ica_found"]:
                st.info(f"{f.name}: no ICA section found — if the alteration "
                        "has ICAs on a continuation sheet, upload that too.")
            found += res["inspections"]
        st.session_state[f"ob_ica_{tail}"] = found

    ica_rows = st.session_state.get(f"ob_ica_{tail}")
    if ica_rows is not None:
        if not ica_rows:
            st.info("No ICA inspection statements extracted yet.")
        else:
            st.caption("Review before saving — wording is captured verbatim "
                       "from the 337.")
            edited = st.data_editor(
                ica_rows, num_rows="dynamic", use_container_width=True,
                key=f"ob_ica_edit_{tail}",
                column_config={
                    "description": st.column_config.TextColumn(
                        "Inspection", width="large"),
                    "interval": st.column_config.TextColumn("Interval"),
                    "doc_number": st.column_config.TextColumn("Reference"),
                    "req_type": st.column_config.TextColumn(
                        "Type", disabled=True),
                    "source_file": st.column_config.TextColumn(
                        "Source", disabled=True),
                })
            if st.button("Save ICA inspections", type="primary"):
                added = 0
                for r in _editor_records(edited):
                    desc = str(r.get("description") or "").strip()
                    if not desc:
                        continue
                    req_id = database.add_requirement(
                        doc_number=r.get("doc_number") or f"337 {tail}",
                        req_type="ICA-337", description=desc,
                        interval=(str(r.get("interval")).strip()
                                  if r.get("interval") else None),
                        applicability=f"tail {tail} only",
                        source_file=r.get("source_file"),
                        tail_number=tail)
                    if req_id:
                        added += 1
                        # An ICA from this tail's own 337 applies by definition.
                        database.set_tail_requirement(
                            aircraft["id"], req_id, applicability.APPLIES,
                            "ICA from this tail's 337", decided_by="auto")
                st.success(f"Saved {added} ICA inspection(s) for {tail}; "
                           "duplicates skipped.")
                st.session_state.pop(f"ob_ica_{tail}", None)

    # --- 4 · Build / refresh the per-tail requirement list -------------------
    st.subheader("4 · Build the requirement list")
    st.caption("Pulls the type library + this tail's own requirements, runs "
               "applicability against serial number and confirmed equipment, "
               "and stores every decision. Re-running never overwrites a "
               "decision a human has made.")
    if st.button("Build / refresh requirement list", type="primary"):
        reqs = database.requirements_for_aircraft(aircraft)
        profile = _profile_with_equipment(aircraft)
        verdicts = applicability.evaluate_all(reqs, profile)
        # Fleet memory: what humans decided about these same requirements on
        # sister ships of this type.
        precedents = database.applicability_precedents(
            aircraft["id"], aircraft.get("aircraft_type_id"))
        adopted = 0
        for req in reqs:
            if req["tail_number"] == tail:
                status, reason = (applicability.APPLIES,
                                  "tail-specific requirement")
            else:
                status, reason = verdicts[req["id"]]
            prec = precedents.get(req["id"], {})
            if status == applicability.REVIEW and len(prec) == 1:
                # Unanimous human precedent on sister ships. Adopting
                # "applies" automatically is safe (worst case: an extra
                # inspection); "not applicable" only ever becomes a
                # suggestion — dropping a required inspection stays a human
                # call (see the adopt button below).
                verdict, n = next(iter(prec.items()))
                if verdict == applicability.APPLIES:
                    status = applicability.APPLIES
                    reason = f"precedent: applies on {n} sister ship(s)"
                    adopted += 1
                elif verdict == applicability.NOT_APPLICABLE:
                    reason = (f"precedent: not applicable on {n} sister "
                              "ship(s) — confirm below")
            database.set_tail_requirement(
                aircraft["id"], req["id"], status, reason, decided_by="auto")
        msg = f"Evaluated {len(reqs)} requirement(s) for {tail}."
        if adopted:
            msg += f" Adopted {adopted} 'applies' precedent(s) from the fleet."
        st.success(msg)

    # NA precedents are only ever suggestions; adopting them is an explicit,
    # attributable human action.
    na_precedents = [
        r for r in database.tail_requirement_report(aircraft["id"])
        if r["applicability"] == applicability.REVIEW
        and "precedent: not applicable" in (r["reason"] or "")]
    if na_precedents:
        st.warning(f"{len(na_precedents)} requirement(s) were marked **not "
                   "applicable** by a reviewer on sister ships of this type.")
        if st.button("Adopt those not-applicable verdicts (recorded as your "
                     "decision)"):
            for r in na_precedents:
                database.set_tail_requirement(
                    aircraft["id"], r["requirement_id"],
                    applicability.NOT_APPLICABLE,
                    "adopted sister-ship precedent", decided_by="human")
            st.success(f"Adopted {len(na_precedents)} precedent verdict(s).")
            st.rerun()

    # --- 5 · Review the stored list ------------------------------------------
    report = [dict(r) for r in database.tail_requirement_report(aircraft["id"])]
    if not report:
        st.caption("No stored requirement list yet — build it above.")
        return
    counts = {"applies": 0, "review": 0, "not_applicable": 0}
    for row in report:
        counts[row["applicability"]] = counts.get(row["applicability"], 0) + 1
    m1, m2, m3 = st.columns(3)
    m1.metric("Applies", counts.get("applies", 0))
    m2.metric("Review", counts.get("review", 0))
    m3.metric("Not applicable", counts.get("not_applicable", 0))

    st.subheader("5 · Review & confirm")
    st.caption("Change any verdict and save — your decision is recorded as "
               "human-confirmed and survives automatic re-runs. Work the "
               "*review* pile down to zero and the tail is onboarded.")
    view = [{
        "requirement_id": r["requirement_id"],
        "reference": r["doc_number"], "type": r["req_type"],
        "description": r["description"], "interval": r["interval"],
        "condition": r["applicability_text"],
        "verdict": r["applicability"], "reason": r["reason"],
        "decided by": r["decided_by"],
    } for r in report]
    edited = st.data_editor(
        view, use_container_width=True, hide_index=True,
        key=f"ob_review_{tail}",
        disabled=["requirement_id", "reference", "type", "description",
                  "interval", "condition", "reason", "decided by"],
        column_config={
            "requirement_id": None,  # hidden, used to write decisions back
            "description": st.column_config.TextColumn(
                "Description", width="large"),
            "verdict": st.column_config.SelectboxColumn(
                "Verdict", options=[applicability.APPLIES,
                                    applicability.REVIEW,
                                    applicability.NOT_APPLICABLE]),
        })
    if st.button("Save my verdicts"):
        original = {r["requirement_id"]: r["applicability"] for r in report}
        changed = 0
        for r in _editor_records(edited):
            rid = r.get("requirement_id")
            if rid in original and r.get("verdict") != original[rid]:
                database.set_tail_requirement(
                    aircraft["id"], rid, r["verdict"],
                    "confirmed by reviewer", decided_by="human")
                changed += 1
        st.success(f"Recorded {changed} human decision(s).")
        if changed:
            st.rerun()


def _confidence_overlay(image_path: Path, result: dict, threshold: float):
    """Draw per-glyph boxes over the scan, highlighting what needs review.

    Confident glyphs get a thin green→red box; glyphs below ``threshold`` get a
    bold red box and a '?' so a reviewer's eye goes straight to them. Returns a
    PIL image, or None if Pillow isn't available.
    """
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return None

    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    bounds = result.get("line_bounds") or []
    for li, line in enumerate(result.get("glyphs") or []):
        y0, y1 = (bounds[li] if li < len(bounds) else (0, img.height - 1))
        for g in line:
            conf = float(g.get("confidence", 0.0))
            x0, x1 = g.get("x0", 0), g.get("x1", 0)
            if conf < threshold:
                draw.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=4)
                draw.text((x0, max(0, y0 - 10)), "?", fill=(255, 0, 0))
            else:
                colour = (int(255 * (1 - conf)), int(255 * conf), 0)
                draw.rectangle([x0, y0, x1, y1], outline=colour, width=2)
    return img


def _flag_uncertain(result: dict, threshold: float) -> list[dict]:
    """Return the glyphs the recognizer read below ``threshold`` — the items a
    human needs to decipher."""
    flagged = []
    for li, line in enumerate(result.get("glyphs") or []):
        for pos, g in enumerate(line):
            if float(g.get("confidence", 0.0)) < threshold:
                flagged.append({
                    "line": li + 1,
                    "position": pos + 1,
                    "best guess": g.get("char", "?"),
                    "confidence": round(float(g.get("confidence", 0.0)), 3),
                })
    return flagged


def page_read_handwriting() -> None:
    """Read a handwritten logbook scan, flagging anything the model can't read
    confidently for human review and correction.

    Dedicated handwriting engine for the one task PaddleOCR (tuned for printed
    text) handles poorly. Runs fully locally — no LLM, no Python ML stack — via
    the embedded-model Go binary. The point is not perfection: uncertain
    characters are surfaced so a person decides them before the text is trusted.
    """
    st.header("📝 Read Handwritten Log")

    ok, message = handwriting_ocr.is_available()
    if not ok:
        st.warning(message)
        st.markdown(
            "**To enable:** build the recognizer and turn it on:\n"
            "```bash\n"
            "cd handwriting && make build   # alphanumeric model is embedded\n"
            "export HANDWRITING_OCR=1\n"
            "```\n"
            "Set `HANDWRITING_BIN` if the binary lives elsewhere."
        )
        return
    st.success(message)

    # Where corrections accumulate as labelled glyphs, and the model that gets
    # fine-tuned on them. Once a personalized model exists, reads use it (an
    # explicit HANDWRITING_MODEL set by the operator still wins).
    corpus_dir = UPLOADS_DIR / "handwriting_corpus"
    adapted_model = corpus_dir / "adapted.gob"
    if adapted_model.is_file() and not os.environ.get("HANDWRITING_MODEL"):
        os.environ["HANDWRITING_MODEL"] = str(adapted_model)
    if os.environ.get("HANDWRITING_MODEL") == str(adapted_model):
        st.caption("🧠 Reading with the personalized model learned from your "
                   "corrections. It keeps improving each time you teach it.")

    c1, c2 = st.columns(2)
    multiline = c1.checkbox(
        "Multi-line page", value=True,
        help="On for a whole logbook page; off for a single line / field box.")
    threshold = c2.slider(
        "Review threshold", 0.0, 1.0, 0.6, 0.05,
        help="Characters the model reads below this confidence are flagged for "
             "you to decide. Raise it to be more cautious.")

    # Only PNG/JPEG — the Go recognizer decodes exactly those (no tiff/bmp).
    uploaded = st.file_uploader(
        "Upload a handwritten scan", type=["png", "jpg", "jpeg"])
    if not uploaded:
        return

    path = save_upload(uploaded, subdir="handwriting")
    # Tie widget state to this specific image so a later upload doesn't inherit
    # the previous scan's edited text.
    file_key = hashlib.md5(path.read_bytes()).hexdigest()[:12]
    with st.spinner("Recognizing…"):
        try:
            # min_conf marks flagged chars with '·' in the read-only text view.
            result = handwriting_ocr.read_file(
                str(path), multiline=multiline, min_conf=threshold)
        except handwriting_ocr.HandwritingOCRError as exc:
            st.error(f"Recognition failed: {exc}")
            return

    flagged = _flag_uncertain(result, threshold)
    mean = result.get("mean_confidence", 0.0)
    m1, m2, m3 = st.columns(3)
    m1.metric("Mean confidence", f"{mean:.0%}")
    m2.metric("Lines read", str(len(result.get("lines") or [])))
    m3.metric("Need review", str(len(flagged)))

    if flagged:
        st.warning(
            f"⚠️ {len(flagged)} character(s) couldn't be read confidently. "
            "They're marked with `·` below and boxed in red on the image — "
            "please correct them before accepting.")
    else:
        st.success("✅ Every character was read above the review threshold.")

    # Read-only view with flagged characters shown as '·'.
    st.subheader("Recognized (· = needs review)")
    st.code(result.get("text", ""), language=None)

    overlay = _confidence_overlay(path, result, threshold)
    if overlay is not None:
        st.subheader("Where to look")
        st.caption("Red box + ? = needs review · green→red = confidence")
        st.image(overlay, use_column_width=True)

    if flagged:
        st.subheader("Items to decipher")
        st.dataframe(flagged, use_container_width=True, hide_index=True)

    # Second brain: snap tokens onto what the database already knows (fleet
    # tails, hardcard part numbers, doc numbers, remembered fixes) so the
    # reviewer starts from the smartest available guess, not the raw read.
    # Per-glyph confidences steer the snapping: characters the net doubted
    # bend easily, characters it was sure of resist.
    raw_text = lexicon.unmask(result) or result.get("text", "")
    smart_text, smart_changes = lexicon.suggest_result(result)
    if smart_changes:
        st.info("🧩 Recognized from memory: " + " · ".join(
            f"`{c['from']}` → `{c['to']}`" for c in smart_changes[:12]) +
            (" …" if len(smart_changes) > 12 else "") +
            " — applied below; edit anything that's wrong.")

    # Human correction: pre-fill with the lexicon-corrected best guess (not
    # the '·' version) so the reviewer only has to fix what's actually wrong.
    st.subheader("Correct & accept")
    corrected = st.text_area(
        "Edit the transcription, fixing any flagged characters:",
        value=smart_text, height=160,
        key=f"hw_corrected_{file_key}")

    a1, a2, a3 = st.columns(3)
    if a1.button("✅ Accept transcription", type="primary"):
        out_path = OUTPUT_DIR / "handwriting" / (Path(uploaded.name).stem + ".txt")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(corrected, encoding="utf-8")
        # Token-level memory: whatever the human fixed relative to the raw
        # read is remembered and auto-suggested on every future scan.
        learned = lexicon.learn(raw_text, corrected)
        st.success(f"Saved reviewed transcription to `{out_path}`."
                   + (f" Remembered {learned} correction(s)." if learned else ""))
        st.download_button("Download .txt", corrected,
                           file_name=out_path.name, mime="text/plain")

    # One click turns the verified text into labelled glyphs and fine-tunes the
    # model on every correction made so far — the recognizer learns this
    # operator's hand a little more with each sign-off it gets wrong.
    if a2.button("🧠 Teach recognizer this correction"):
        corpus_dir.mkdir(parents=True, exist_ok=True)
        with st.spinner("Learning from your correction…"):
            try:
                res = handwriting_ocr.learn_from_correction(
                    str(path), corrected, str(corpus_dir),
                    multiline=multiline, model_out=str(adapted_model))
            except handwriting_ocr.HandwritingOCRError as exc:
                st.error(f"Could not learn from correction: {exc}")
            else:
                lexicon.learn(raw_text, corrected)  # token memory too
                if res.get("retrained"):
                    # Same precedence as at page load: an operator's explicit
                    # HANDWRITING_MODEL keeps winning; we only (re)point the
                    # env var when it is unset or already ours.
                    current = os.environ.get("HANDWRITING_MODEL")
                    if not current or current == str(adapted_model):
                        os.environ["HANDWRITING_MODEL"] = str(adapted_model)
                    st.success(
                        f"Learned {res.get('labeled', 0)} character(s) from "
                        f"your correction; model retrained on all "
                        f"{res.get('corpus_size', 0)} example(s) collected so "
                        f"far (corpus accuracy "
                        f"{res.get('corpus_accuracy', 0.0):.0%}). Future "
                        "reads use the improved model automatically.")
                else:
                    st.success(
                        f"Saved {res.get('line_samples', 0)} whole-line "
                        "sample(s) for the cursive reader. No characters "
                        "aligned cleanly enough for glyph training yet — "
                        "the model retrains once some do.")
                if res.get("lines_skipped"):
                    st.info(
                        f"{res['lines_skipped']} line(s) couldn't be matched "
                        "character-for-character against your text (sloppy "
                        "strokes sometimes merge or split under segmentation) "
                        "and were skipped rather than guessed. Use *Save "
                        "flagged glyphs* below to label those by hand.")

    # Capture the uncertain glyphs so corrections become training data.
    if flagged and a3.button("📁 Save flagged glyphs for retraining"):
        review_dir = UPLOADS_DIR / "handwriting_review" / Path(uploaded.name).stem
        try:
            n = handwriting_ocr.export_uncertain_glyphs(
                str(path), str(review_dir), max_conf=threshold,
                multiline=multiline)
            st.success(
                f"Wrote {n} uncertain glyph image(s) to `{review_dir}`. Sort "
                "them into per-character folders and run `handwriting train "
                "-dir …` to teach the model your hand (see "
                "`handwriting/TRAINING.md`).")
        except handwriting_ocr.HandwritingOCRError as exc:
            st.error(f"Could not export glyphs: {exc}")


PAGES = {
    "Dashboard": page_dashboard,
    "Aircraft Profile": page_aircraft_profile,
    "Onboard Aircraft": page_onboard_aircraft,
    "Read Handwritten Log": page_read_handwriting,
    "Upload Records": page_upload_records,
    "Upload Requirements": page_upload_requirements,
    "Upload Inspections": page_upload_inspections,
    "Upload Veryon Export": page_upload_veryon,
    "Reconstruct Form": page_reconstruct,
    "Gap Analysis": page_gap_analysis,
    "Template Builder": page_template_builder,
}


def main() -> None:
    st.set_page_config(
        page_title="Aviation Maintenance Records Processor",
        page_icon="🛩️", layout="wide",
    )

    # Business-hours gate (hosted instance only; no-op locally).
    is_open, schedule = access_control.business_open()
    if not is_open:
        st.title("🛩️ Temporarily closed")
        st.info(f"This tool is available {schedule}. Please check back then.")
        st.stop()

    # Single-user gate: hold one active session at a time.
    session_id = st.session_state.setdefault("session_id", uuid.uuid4().hex)
    if not access_control.acquire_single_user(session_id):
        st.title("🛩️ In use")
        st.warning("Someone else is using the tool right now. Please try "
                   "again in a few minutes.")
        if st.button("Retry"):
            st.rerun()
        st.stop()

    db_path = bootstrap()

    choice = st.sidebar.radio("Navigate", list(PAGES.keys()))
    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Mode: {'No-LLM (manual)' if not qwen_client.llm_enabled() else 'LLM'}")

    if choice == "Dashboard":
        page_dashboard(db_path)
    else:
        PAGES[choice]()


if __name__ == "__main__":
    main()
