---
name: convert-document
description: When the user wants to turn a document into another format, such as Word to PDF, PDF to text or Markdown to Word.
---

1. Read the original with read_file to know what is in it.
2. For Word and Markdown, write the new file with write_file: it makes .docx, .md, .txt and .pdf files from text.
3. For things write_file can't do (keeping the layout of a PDF, tables, images), use run_python with a package installed by install_package: python-docx for Word, pypdf for PDF, markdown for HTML.
4. Save the new file next to the original, with the same name and the new extension, and tell the user its name.
