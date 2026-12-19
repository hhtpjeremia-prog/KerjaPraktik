%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%
%%% File `KP-ITS.cls' ini ditujukan untuk menulis laporan Kerja Praktek menggunakan LaTeX untuk program studi Sarjana di Departemen Matematika, Institut Teknologi Sepuluh Nopember, Surabaya.
%%%
%%% Komentar, saran, koreksi, modifikasi untuk file ini dipersilakan
%%%
%%% File Original dibuat oleh: Dr. Mahmud Yunus, M.Si untuk keperluan Tugas Akhir
%%% NIP 19620407 198703 1 005
%%% <yunusm@matematika.its.ac.id>
%%%
% Revisi oleh: Dr. Ridho Nur Rohman Wijaya, S.Mat., M.Mat.
% <rinroya@its.ac.id>
% Revisi: Penyeragaman Format A5 (2026) yang telah disetujui oleh Kepala Prodi Sarjana Matematika Institut Teknologi Sepuluh Nopember.

%%%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%
\ProvidesClass{files/KP-ITS}[12/12/2010 v1.01]
\NeedsTeXFormat{LaTeX2e}
\LoadClass[a5paper,11pt,twoside,openright,final]{book}
\RequirePackage[hmargin={2.5cm,2cm},vmargin={2.5cm,2.5cm}]{geometry}
\RequirePackage{graphicx}
\RequirePackage{amssymb,amsmath,amsthm,amsfonts,indentfirst,
                tabularx,ifthen}

\RequirePackage{float}
\RequirePackage{setspace}
\RequirePackage{afterpage}
\RequirePackage[table]{xcolor}
\RequirePackage{lmodern}
\RequirePackage{pdfpages}
\RequirePackage{hyperref}
\RequirePackage{har2nat}
\RequirePackage{transparent}
\RequirePackage{adjustbox}
% \RequirePackage[nosectionbib]{apacite}
% \RequirePackage{mathpazo}
% \RequirePackage{mathptmx}


\newcolumntype{L}[1]{>{\raggedright\let\newline\\\arraybackslash\hspace{0pt}}m{#1}}
\newcolumntype{C}[1]{>{\centering\let\newline\\\arraybackslash\hspace{0pt}}m{#1}}
\newcolumntype{R}[1]{>{\raggedleft\let\newline\\\arraybackslash\hspace{0pt}}m{#1}}

\newcommand{\@judul}{Judul T.A.}
\DeclareRobustCommand{\Judul}[1]{%
    \renewcommand{\@judul}{#1}%
}
\newcommand{\@juduleng}{The Title}
\DeclareRobustCommand{\JudulEng}[1]{%
    \renewcommand{\@juduleng}{#1}%
}
\newcommand{\@nama}{Nama Mahasiswa}
\DeclareRobustCommand{\Nama}[1]{%
   \renewcommand{\@nama}{#1}%
}

\newcommand{\@NRP}{1210100999}
\DeclareRobustCommand{\NRP}[1]{%
   \renewcommand{\@NRP}{#1}
}
\newcommand\@jur{Matematika}
\DeclareRobustCommand\Departemen[1]{%
   \renewcommand\@jur{#1}
}
\newcommand\@dept{Mathematics}
\DeclareRobustCommand\Department[1]{%
   \renewcommand\@dept{#1}
}
\newcommand\@bidstudi{Pemodelan dan Simulasi Sistem}
\DeclareRobustCommand\BidangStudi[1]{%
   \renewcommand\@bidstudi{#1}
}
\newcommand\@thn{2010}
\DeclareRobustCommand\Tahun[1]{%
   \renewcommand\@thn{#1}
}

\newcommand\@bulan{Desember}
\DeclareRobustCommand\Bulan[1]{%
   \renewcommand\@bulan{#1}
}

\newcommand\@month{December}
\DeclareRobustCommand\Month[1]{%
   \renewcommand\@month{#1}
}

\newcommand\@harisetuju{Senin}
\DeclareRobustCommand\HariDisetujui[1]{%
   \renewcommand\@harisetuju{#1}
}


\newcommand\@tglsetuju{12 Desember 2010}
\DeclareRobustCommand\TanggalDisetujui[1]{%
   \renewcommand\@tglsetuju{#1}
}

\newcommand\@approvaldate{12 December 2010}
\DeclareRobustCommand\ApprovalDate[1]{%
   \renewcommand\@approvaldate{#1}
}

\newcommand\@tempatsetuju{Surabaya}
\DeclareRobustCommand\TempatDisetujui[1]{%
   \renewcommand\@tempatsetuju{#1}
}

\newcommand\@fak{Matematika dan Ilmu Pengetahuan Alam}
\newcommand\@faks{MIPA}
\DeclareRobustCommand\Fakultas[2]{%
   \renewcommand\@fak{#1}
   \renewcommand\@faks{#2}
}
\newcommand\@fac{Mathematics and Natural Sciences}
\DeclareRobustCommand\Faculty[1]{%
   \renewcommand\@fac{#1}
}
\newcommand\@pbbsatu{Nama Pembimbing Pertama}
\DeclareRobustCommand\Pembimbing[1]{%
   \renewcommand{\@pbbsatu}{#1}%
}
\newcommand\@NIPpbbsatu{12345678 123456 1 123}
\DeclareRobustCommand\NIPPembimbing[1]{%
   \renewcommand{\@NIPpbbsatu}{#1}%
}
\newcommand\@pujsatu{Nama Penguji Pertama}
\newcommand\@pujdua{Nama Penguji Ke-dua}
\newcommand\@pujtiga{}
\DeclareRobustCommand\Penguji[3]{%
   \renewcommand{\@pujsatu}{#1}%
   \renewcommand{\@pujdua}{#2}%
   \renewcommand{\@pujtiga}{#3}%
}
\newcommand\@NIPpujsatu{12345678 123456 1 123}
\newcommand\@NIPpujdua{12345678 123456 1 123}
\newcommand\@NIPpujtiga{12345678 123456 1 123}
\DeclareRobustCommand\NIPPenguji[3]{%
   \renewcommand{\@NIPpujsatu}{#1}%
   \renewcommand{\@NIPpujdua}{#2}%
   \renewcommand{\@NIPpujtiga}{#3}%
}

\newcommand\@NIPkadep{19710513 199702 1 001}
\DeclareRobustCommand\NIPKadep[1]{%
   \renewcommand\@NIPkadep{#1}
}

\newcommand\@kadep{Nama Kepala Departemen}
\DeclareRobustCommand\Kadep[1]{%
   \renewcommand\@kadep{#1}
}

\newcommand\@singfak{FSAD}
\DeclareRobustCommand\SingkatanFakultas[1]{%
   \renewcommand\@singfak{#1}
}

\newcommand\@singfakeng{SCIENTICS}
\DeclareRobustCommand\SingkatanFakultasEng[1]{%
   \renewcommand\@singfakeng{#1}
}


\newcommand\@kodematakuliah{SM234801}
\DeclareRobustCommand\KodeMataKuliah[1]{%
   \renewcommand\@kodematakuliah{#1}
}

\newcommand\@pbblapangan{Nama Pembimbing Lapangan}
\DeclareRobustCommand\PembimbingLapangan[1]{%
   \renewcommand\@pbblapangan{#1}
}

\newcommand\@jabatanlapangan{Jabatan Pembimbing Lapangan}
\DeclareRobustCommand\JabatanPembimbingLapangan[1]{%
   \renewcommand\@jabatanlapangan{#1}
}

\newcommand\@tempatKP{TU Matematika}
\DeclareRobustCommand\TempatKP[1]{%
   \renewcommand\@tempatKP{#1}
}

\newcommand\@alamatKP{Surabaya}
\DeclareRobustCommand\KotaAlamatKP[1]{%
   \renewcommand\@alamatKP{#1}
}

\newcommand{\katakunci}[1]{%
    \vspace*{1ex}
    \noindent\\
    \begin{tabularx}{\textwidth}{@{}lX@{}}
        \textbf{Kata kunci:} & #1
        % \textbf{Kata kunci:} & \textit{#1}
    \end{tabularx}
}
\newcommand{\keywords}[1]{%
    \vspace*{1ex}
    \noindent\\
    \begin{tabularx}{\textwidth}{@{}lX@{}}
        \textbf{Keywords:} & #1
        % \textbf{Keywords:} & \textit{#1}
    \end{tabularx}
}

\newcommand\BagianAwal{%
    \frontmatter
    \pagestyle{fancy}
    \fancyhf{}
    \fancyfoot[R]{\ifthenelse{\isodd{\value{page}}}{\thepage}{}}
    \fancyfoot[L]{\ifthenelse{\isodd{\value{page}}}{}{\thepage}}
    \setstretch{1}
}

\newcommand\BagianInti{%--------------------
    \cleardoublepage
    \mainmatter
    \pagestyle{fancy}
    \fancyhf{}
    \fancyfoot[R]{\ifthenelse{\isodd{\value{page}}}{\thepage}{}}
    \fancyfoot[L]{\ifthenelse{\isodd{\value{page}}}{}{\thepage}}
    \setstretch{1}
}
\definecolor{blueITS}{RGB}{0,103,172}
\definecolor{greenFakultas}{RGB}{15,129,64}
\renewcommand{\baselinestretch}{1}
\newcommand*{\changepagecolor}{%
  \@ifnextchar[\@changepagecolor@i\@changepagecolor@ii
}
% Case: \changepagecolor[...]{...}
\def\@changepagecolor@i[#1]#2{%
  \@changepagecolor@do{[{#1}]{#2}}%
}
% Case: \changepagecolor{...}
\newcommand*{\@changepagecolor@ii}[1]{%
  \@changepagecolor@do{{#1}}%
}
\newcommand*{\@changepagecolor@do}[1]{%
  % Fill the remaining space with a colored rule
  \begingroup
    \offinterlineskip
    \hbox to 0pt{%
      \kern-\paperwidth
      \vtop to 0pt{%
        \color#1%
        \hrule width 2\paperwidth height \paperheight
        \vss
      }%
      \hss
    }%
  \endgroup
  % Set page color for the next page
  \afterpage{\pagecolor#1}%
}

\newcommand\Cover{%
    \newgeometry{left=2.5cm, right=2cm, top=0.75cm, bottom=2cm}
    \cleardoublepage\thispagestyle{empty}
    \color{white}
    \begin{flushleft}
    \hspace{-5mm}\includegraphics[height=2.25cm]{figs/logoITSBiru.png}\hfill\includegraphics[height=2.25cm]{figs/logoPerusahaan.png}\\
    \vspace{0.75cm}
    \changepagecolor{blueITS}\afterpage{\nopagecolor}
    \vspace{1.4cm}
    \textsf{\noindent
    {\fontsize{12}{2}\selectfont{\textbf{KERJA PRAKTEK~-~\@kodematakuliah}}}\\
    \vspace{0.7cm}
    {\fontsize{12}{2}\selectfont{\textbf{\@tempatKP}}}\\
    \vspace{0.7cm}
    {
    {\fontsize{12}{2}\selectfont{\textbf{\MakeUppercase{\@judul}}}}\\
    }
    \vspace{0.7cm}
    {\fontsize{12}{2}\selectfont{\textbf{\MakeUppercase{\@nama}}}
    }\\{\fontsize{12}{2}\selectfont{NRP \@NRP}}\\
    \vspace{1.0cm}
    {\fontsize{12}{2}\selectfont{Dosen Pembimbing}}\\
    {\fontsize{12}{2}\selectfont{\textbf{\@pbbsatu}}}\\
    NIP \@NIPpbbsatu\\
    \vspace{0.45cm}
    \textbf{Program Studi Sarjana}\\
    Departemen~\@jur\\
    Fakultas~\@fak\\
    Institut Teknologi Sepuluh Nopember\\
    Surabaya\\
    \@thn
    }
    \end{flushleft}
    \color{black}
    \restoregeometry
}

\newcommand\LembarJudul{%
    \newgeometry{left=2.5cm, right=2cm, top=0.75cm, bottom=2cm}
    \cleardoublepage\thispagestyle{empty}
    \begin{flushleft}
    \hspace{-5mm}\includegraphics[height=2.25cm]{figs/logoITS}\hfill\includegraphics[height=2.25cm]{figs/logoPerusahaan.png}\\
    \vspace{0.75cm}
    {\color{blueITS}\makebox[\textwidth]{\rule{200cm}{1cm}}}\\
    \vspace{0.7cm}
    \textsf{\noindent
    {\fontsize{12}{2}\selectfont{\textbf{KERJA PRAKTEK~-~\@kodematakuliah}}}\\
    \vspace{0.7cm}
    {\fontsize{12}{2}\selectfont{\textbf{\@tempatKP}}}\\
    \vspace{0.7cm}
    {
    {\fontsize{12}{2}\selectfont{\textbf{\MakeUppercase{\@judul}}}}\\
    }
    \vspace{0.7cm}
    {\fontsize{12}{2}\selectfont{\textbf{\MakeUppercase{\@nama}}}
    }\\{\fontsize{12}{2}\selectfont{NRP \@NRP}}\\
    \vspace{1.0cm}
    {\fontsize{12}{2}\selectfont{Dosen Pembimbing}}\\
    {\fontsize{12}{2}\selectfont{\textbf{\@pbbsatu}}}\\
    NIP \@NIPpbbsatu\\
    \vspace{0.45cm}
    \textbf{Program Studi Sarjana}\\
    Departemen~\@jur\\
    Fakultas~\@fak\\
    Institut Teknologi Sepuluh Nopember\\
    Surabaya\\
    \@thn
    }
    \end{flushleft}
    \restoregeometry
}

\newcommand\TitlePage{%
    \newgeometry{left=2.5cm, right=2cm, top=0.75cm, bottom=2cm}
    \cleardoublepage\thispagestyle{empty}
    \begin{flushleft}
    \hspace{-5mm}\includegraphics[height=2.25cm]{figs/logoITS}\hfill\includegraphics[height=2.25cm]{figs/logoPerusahaan.png}\\
    \vspace{0.75cm}
    {\color{blueITS}\makebox[\textwidth]{\rule{200cm}{1cm}}}\\
    \vspace{0.7cm}
    \textsf{\noindent
    {\fontsize{12}{2}\selectfont{\textbf{PRACTICAL WORK~-~\@kodematakuliah}}}\\
    \vspace{0.7cm}
    {\fontsize{12}{2}\selectfont{\textbf{\@tempatKP}}}\\
    \vspace{0.7cm}
    {
    {\fontsize{12}{2}\selectfont{\textbf{\MakeUppercase{\@juduleng}}}}\\
    }
    \vspace{0.7cm}
    {\fontsize{12}{2}\selectfont{\textbf{\MakeUppercase{\@nama}}}
    }\\{\fontsize{12}{2}\selectfont{NRP \@NRP}}\\
    \vspace{1.0cm}
    {\fontsize{12}{2}\selectfont{Advisor}}\\
    {\fontsize{12}{2}\selectfont{\textbf{\@pbbsatu}}}\\
        NIP \@NIPpbbsatu\\
    \vspace{0.45cm}
    \textbf{Undergraduate Study Program}\\
    Department of~\@dept\\
    Faculty of~\@fac\\
    Institut Teknologi Sepuluh Nopember\\
    Surabaya\\
    \@thn
    }
    \end{flushleft}
    \restoregeometry
}

\newcommand\LembarPengesahanIFile{
\cleardoublepage
\setcounter{page}{1}
\phantomsection
\addcontentsline{toc}{chapter}{LEMBAR PENGESAHAN I}
\includepdf[pages=-]{files/LembarPengesahanI.pdf}
}

\newcommand\ApprovalSheetIFile{
\cleardoublepage
\phantomsection
\addcontentsline{toc}{chapter}{APPROVAL SHEET I}
\includepdf[pages=-]{files/ApprovalSheetI.pdf}
}

\newcommand\LembarPengesahanIIFile{
\cleardoublepage
\phantomsection
\addcontentsline{toc}{chapter}{LEMBAR PENGESAHAN II}
\includepdf[pages=-]{files/LembarPengesahanII.pdf}
}

\newcommand\ApprovalSheetIIFile{
\cleardoublepage
\phantomsection
\addcontentsline{toc}{chapter}{APPROVAL SHEET II}
\includepdf[pages=-]{files/ApprovalSheetII.pdf}
}

\newcommand\LembarPengesahanI{%
\cleardoublepage
\setcounter{page}{1}
\AddToShipoutPictureBG*{\AtPageLowerLeft{\includegraphics[width=\paperwidth,height=\paperheight]{figs/WatermarkLembarPengesahan.jpg}}}%
\begin{center}
~\vspace{-1cm}\\
{\fontsize{12}{2}\selectfont{\textbf{LEMBAR PENGESAHAN I}}}\vspace{0.55cm}\\
\textbf{\MakeUppercase{\@judul}}\vspace{0.35cm}\\
\textbf{KERJA PRAKTEK}\vspace{0.35cm}\\
\@tempatKP\\ \@alamatKP\vspace{0.35cm}\\
    Oleh: \textbf{\@nama}\\
    NRP~\@NRP\vspace{0.35cm}\\
    Surabaya, \@tglsetuju \vspace{0.35cm}\\
Menyetujui\\
\textbf{Dosen Pembimbing}\\
\vspace{1.15cm}
\underline{\@pbbsatu}\\
NIP~\@NIPpbbsatu \vspace{0.35cm}\\
Mengetahui\\
\textbf{Kepala Departemen Matematika}\\
\vspace{1.15cm}
\underline{\@kadep}\\
NIP~\@NIPkadep\\
\end{center}
\phantomsection
\addcontentsline{toc}{chapter}{LEMBAR PENGESAHAN I}
}

\newcommand\LembarPengesahanII{%
\cleardoublepage
\AddToShipoutPictureBG*{\AtPageLowerLeft{\includegraphics[width=\paperwidth,height=\paperheight]{figs/WatermarkLembarPengesahan.jpg}}}%
\begin{center}
~\vspace{-1cm}\\
{\fontsize{12}{2}\selectfont{\textbf{LEMBAR PENGESAHAN II}}}\vspace{1cm}\\
\textbf{\MakeUppercase{\@judul}}\vspace{0.5cm}\\
\textbf{KERJA PRAKTEK}\vspace{0.5cm}\\
\@tempatKP\\ \@alamatKP\vspace{0.5cm}\\
        Oleh: \textbf{\@nama}\\
        NRP~\@NRP\vspace{0.5cm}\\
        Surabaya, \@tglsetuju\\
       \vspace{0.5cm}
Menyetujui\\
\textbf{Pembimbing Lapangan}\\
\vspace{1.5cm}
\underline{\@pbblapangan}\\
\@jabatanlapangan\\
\end{center}
\phantomsection
\addcontentsline{toc}{chapter}{LEMBAR PENGESAHAN II}
}

\newcommand\ApprovalSheetI{%
\cleardoublepage
\AddToShipoutPictureBG*{\AtPageLowerLeft{\includegraphics[width=\paperwidth,height=\paperheight]{figs/WatermarkLembarPengesahan.jpg}}}%
\begin{center}
~\vspace{-0.8cm}\\
{\fontsize{12}{2}\selectfont{\textbf{APPROVAL SHEET I}}}\vspace{0.55cm}\\
\textbf{\MakeUppercase{\@juduleng}}\vspace{0.35cm}\\
\textbf{PRACTICAL WORK}\vspace{0.35cm}\\
\@tempatKP\\ \@alamatKP\vspace{0.35cm}\\
        By: \textbf{\@nama}\\
        NRP~\@NRP\vspace{0.35cm}\\
        Surabaya, \@approvaldate\\
       \vspace{0.35cm}
Approved by\\
\textbf{Advisor}\\
\vspace{1.15cm}
\underline{\@pbbsatu}\\
NIP~\@NIPpbbsatu \vspace{0.35cm}\\
Acknowledged by\\
\textbf{Head of Mathematics Department}\\
\vspace{1.15cm}
\underline{\@kadep}\\
NIP~\@NIPkadep\\
\end{center}
\phantomsection
\addcontentsline{toc}{chapter}{APPROVAL SHEET I}
}

\newcommand\ApprovalSheetII{%
\cleardoublepage
\AddToShipoutPictureBG*{\AtPageLowerLeft{\includegraphics[width=\paperwidth,height=\paperheight]{figs/WatermarkLembarPengesahan.jpg}}}%
\begin{center}
{\fontsize{12}{2}\selectfont{\textbf{APPROVAL SHEET II}}}\vspace{1cm}\\
\textbf{\MakeUppercase{\@juduleng}}\vspace{0.5cm}\\
\textbf{PRACTICAL WORK}\vspace{0.5cm}\\
\@tempatKP\\ \@alamatKP\vspace{0.5cm}\\
        By: \textbf{\@nama}\\
        NRP~\@NRP\vspace{1cm}\\
        Surabaya, \@approvaldate\\
       \vspace{0.5cm}
Approved by\\
\textbf{Field Advisor}\\
\vspace{1.5cm}
\underline{\@pbblapangan}\\
\@jabatanlapangan\\
\end{center}
\phantomsection
\addcontentsline{toc}{chapter}{APPROVAL SHEET II}
}

\newcommand\LembarOrisinalitas{
\cleardoublepage
    \begin{center}
        {\fontsize{12}{2}\selectfont{\textbf{PERNYATAAN ORISINALITAS}}}
    \end{center}\vspace{0.5cm}
    \noindent
    Yang bertanda tangan disini:\vspace{0.5cm}\\
    \begin{tabular}{lcl}
        Nama Mahasiswa &:& \@nama\\
        && NRP~\@NRP \\
        Departemen &:& \@jur~\@singfak~-~ITS\\
        Dosen Pembimbing &:& \@pbbsatu\\
        && NIP~\@NIPpbbsatu \\
        Pembimbing Lapangan &:& \@pbblapangan\\
        && \@jabatanlapangan \\
    \end{tabular}\vspace{0.5cm}\\
 dengan ini menyatakan bahwa Kerja Praktek dengan judul “\@judul” adalah hasil karya sendiri, bersifat orisinal, dan ditulis dengan mengikuti kaidah penulisan ilmiah.\\\\
Bilamana di kemudian hari ditemukan ketidaksesuaian dengan pernyataan ini, maka saya bersedia menerima sanksi sesuai dengan ketentuan yang berlaku di Institut Teknologi Sepuluh Nopember.\\ \vspace{0.25cm}
    \begin{flushright}
    \begin{tabular}{l}
    		Surabaya, \@tglsetuju\\
    		Mahasiswa\\
    		\\
    		\fbox{
            \begin{tabular}[c]{@{}l@{}}Materai\\ 10.000\end{tabular}}
            \\
            \\
    		\underline{\@nama}\\
    		NRP~\@NRP
    	\end{tabular}
    \end{flushright}

\phantomsection
\addcontentsline{toc}{chapter}{PERNYATAAN ORISINALITAS}
}

\newcommand\OriginalitySheet{
\cleardoublepage
    \begin{center}
        {\fontsize{12}{2}\selectfont{\textbf{STATEMENT OF ORIGINALITY}}}
    \end{center}\vspace{0.5cm}
    \noindent
    The undersigned below:\vspace{0.5cm}\\
    \begin{tabular}{lcl}
        Name of student &:& \@nama\\
        && NRP~\@NRP \\
        Department &:& \@dept~\@singfakeng~-~ITS\\
        Advisor &:& \@pbbsatu\\
        && NIP~\@NIPpbbsatu \\
        Field Advisor &:& \@pbblapangan\\
        && \@jabatanlapangan \\
    \end{tabular}\vspace{0.5cm}\\
hereby declare that the Practical Work with the title of “\@juduleng” is the result of my own work, is original, and is written by following the rules of scientific writing.\\\\
If in the future there is a discrepancy with this statement, then I am willing to accept sanctions in accordance with the provisions that apply at Institut Teknologi Sepuluh Nopember.\\ \vspace{0.25cm}
    \begin{flushright}
    \begin{tabular}{l}
    		Surabaya, \@approvaldate\\
    		Student\\
    		\\
    		\\
            \\
            \\
    		\underline{\@nama}\\
    		NRP~\@NRP
    	\end{tabular}
    \end{flushright}
\phantomsection
\addcontentsline{toc}{chapter}{STATEMENT OF ORIGINALITY}
}

\newenvironment*{Abstrak}{%-------------------------------
  \cleardoublepage
  \begin{center}
  % \setstretch{1.5}
        {\fontsize{12}{2}\selectfont{\MakeUppercase{\textbf{\@judul}}}}
    \end{center}
\begin{flushleft}
  \begin{tabular}{lcl}
        Nama Mahasiswa &:& \@nama\\
        && NRP~\@NRP \\
        Departemen &:& \@jur~\@singfak~-~ITS\\
        Dosen Pembimbing &:& \@pbbsatu\\
        && NIP~\@NIPpbbsatu \\
        Pembimbing Lapangan &:& \@pbblapangan\\
        && \@jabatanlapangan \\
    \end{tabular}
  \\
\end{flushleft}
  \textbf{Abstrak}
  \phantomsection
  \addcontentsline{toc}{chapter}{ABSTRAK}
  % \setstretch{1.5}
  \par}{\normalfont\normalsize
}
\newenvironment*{Abstract}{%-------------------------------
  \cleardoublepage
    \begin{center}
    % \setstretch{1.5}
        {\fontsize{12}{2}\selectfont{{\bf\MakeUppercase{\@juduleng}}}}
    \end{center}
\begin{flushleft}
  \begin{tabular}{lcl}
        Student Name &:& \@nama\\
        && NRP~\@NRP \\
        Department &:& \@dept~\@singfakeng~-~ITS\\
        Advisor &:& \@pbbsatu\\
        && NIP~\@NIPpbbsatu \\
        Field Advisor &:& \@pbblapangan\\
        && \@jabatanlapangan \\
    \end{tabular}
    \\
    \end{flushleft}
    \textbf{Abstract}
\phantomsection
  \addcontentsline{toc}{chapter}{ABSTRACT}
  % \setstretch{1.5}
  \par}{\normalfont\normalsize
}
\newcommand{\KataPengantar}{%-----------------
    \cleardoublepage
    \centerline{\large\bfseries KATA PENGANTAR}
    \phantomsection
    \addcontentsline{toc}{chapter}{KATA PENGANTAR}\vspace{1cm}
}
\newcommand{\UcapanTerimaKasih}{%-----------------
	\cleardoublepage
	\centerline{\large\bfseries UCAPAN TERIMA KASIH}
    \phantomsection
	\addcontentsline{toc}{chapter}{UCAPAN TERIMA KASIH}\vspace{1cm}
}
\newcommand{\DaftarIsi}{%---------------------
    \cleardoublepage
    \pagestyle{fancy}
    %\renewcommand\harvardand{dan}
    \phantomsection
    \addcontentsline{toc}{chapter}{DAFTAR ISI}
    \tableofcontents
}
\newcommand{\DaftarGambar}{%----------------------
    \cleardoublepage
    \phantomsection
    \addcontentsline{toc}{chapter}{DAFTAR GAMBAR}
    \listoffigures
}
\newcommand{\DaftarTabel}{%----------------------
    \cleardoublepage
    \phantomsection
    \addcontentsline{toc}{chapter}{DAFTAR TABEL}
    \listoftables
}

\newcommand{\DaftarLampiran}{%----------------------
   \cleardoublepage
   \phantomsection
   \addcontentsline{toc}{chapter}{DAFTAR LAMPIRAN}
   \begin{center}
    {\fontsize{12}{2}\selectfont{\textbf{DAFTAR LAMPIRAN}}}\vspace{1cm}\\
    \end{center}

    \appendix
    \renewcommand\thesection{\arabic{section}}
    \setcounter{figure}{0}
    \setcounter{table}{0}
    \renewcommand\thefigure{\figurename~L.\@arabic\c@figure}
    \renewcommand\thetable{\tablename~L.\@arabic\c@table}
    % \setcounter{chapter}{0}
    % \setcounter{section}{0}
}
\newcommand{\DaftarSimbol}{%----------------------
    \cleardoublepage
    \phantomsection
    \addcontentsline{toc}{chapter}{DAFTAR SIMBOL}
    \begin{center}
    {\fontsize{12}{2}\selectfont{\textbf{DAFTAR SIMBOL}}}\vspace{1cm}
    \end{center}
}

%%%%---------------------------------
\newcommand{\DaftarPustaka}{%---------------------
    \cleardoublepage
    \phantomsection
    \addcontentsline{toc}{chapter}{DAFTAR PUSTAKA}
    \renewcommand\bibname{DAFTAR PUSTAKA}
    \bibliographystyle{files/itsbib}
    \bibliography{files/daftarPustaka}
    }
%%%%---------------------------------

\renewcommand\chapter{\if@openright\cleardoublepage\else\clearpage\fi
                    \thispagestyle{fancy}%
                    \global\@topnum\z@
                    \@afterindentfalse
                    \secdef\@chapter\@schapter}
\gdef\@chapter[#1]#2{\ifnum \c@secnumdepth >\m@ne
                       \if@mainmatter
                         \refstepcounter{chapter}%
                         \typeout{\@chapapp\space\thechapter.}%
                         \addcontentsline{toc}{chapter}%
                                   {\protect\numberline{\@chapapp~\space\thechapter}#1}%
                       \else
                         \addcontentsline{toc}{chapter}{\@chapapp\space#1}%
                       \fi
                    \else
                      \addcontentsline{toc}{chapter}{#1}%
                    \fi
                    \chaptermark{#1}%
                    \addtocontents{lof}{\protect\addvspace{10\p@}}%
                    \addtocontents{lot}{\protect\addvspace{10\p@}}%
                    \if@twocolumn
                      \@topnewpage[\@makechapterhead{#2}]%
                    \else
                      \@makechapterhead{#2}%
                      \@afterheading
                    \fi}
\gdef\@makechapterhead#1{%
  \vspace*{5\p@}%
  {\parindent \z@ \centering\normalfont
    \ifnum \c@secnumdepth >\m@ne
      \if@mainmatter
        \large\bfseries \MakeUppercase\@chapapp\space \thechapter
        \par
      \fi
    \fi
    \large\bfseries\MakeUppercase{#1}\par\nobreak
    \vskip 40\p@
  }}
\gdef\@schapter#1{\@makeschapterhead{#1}%
                 \@afterheading
                 }
\gdef\@makeschapterhead#1{%
  \vspace*{5\p@}%
  {\parindent \z@ \centering
    \normalfont
    \interlinepenalty\@M
    \large\bfseries\MakeUppercase{#1}\par\nobreak
    \vskip 40\p@
}}
\renewcommand\section{\@startsection {section}{1}{\z@}%
                                   {-1.5ex \@plus -1ex \@minus -.2ex}%
                                   {1ex \@plus.2ex}%
                                   {\normalfont\normalsize\bfseries}}
\renewcommand\subsection{\@startsection{subsection}{2}{\z@}%
                                     {-1.5ex\@plus -1ex \@minus -.2ex}%
                                     {1ex \@plus .2ex}%
                                     {\normalfont\normalsize\bfseries}}
\renewcommand\subsubsection{\@startsection{subsubsection}{3}{\z@}%
                                     {-.25ex\@plus -1ex \@minus -.2ex}%
                                     {.01ex \@plus.2ex}%
                                     {\normalfont\normalsize\bfseries}}
\renewcommand\paragraph{\@startsection{paragraph}{4}{\z@}%
                                    {.25ex \@plus1ex \@minus.2ex}%
                                    {-1.5em}%
                                    {\normalfont\normalsize\bfseries}}
\renewcommand*\thechapter{\@arabic\c@chapter}
\renewcommand*\thesection{\@arabic\c@chapter.\@arabic\c@section}

%%%-------------setting daftar isi/tabel/gambar------------------
\renewcommand\@dotsep{2}
\renewcommand*\l@chapter[2]{%
  \ifnum \c@tocdepth >\m@ne
    \addpenalty{-\@highpenalty}%
    \vskip 0.5em \@plus\p@
    \setlength\@tempdima{5em}%
    \begingroup
      \parindent \z@ \rightskip \@pnumwidth
      \parfillskip -\@pnumwidth
      \leavevmode %\bfseries
      \advance\leftskip\@tempdima
      \hskip -\leftskip
      #1\nobreak\hfil \nobreak
      \hb@xt@\@pnumwidth{\hss #2}
      \par
      \penalty\@highpenalty
    \endgroup
  \fi}
\renewcommand*\l@section{\@dottedtocline{1}{2.8em}{2.2em}}
\renewcommand*\l@subsection{\@dottedtocline{2}{5em}{2.75em}}
\renewcommand*\l@subsubsection{\@dottedtocline{3}{7.8em}{4.1em}}
\renewcommand*\l@figure{\@dottedtocline{1}{1.5em}{6em}}
\renewcommand*\l@table{\@dottedtocline{1}{1.5em}{5em}}
%%%%%%------------------------
\renewcommand\theequation
  {\ifnum \c@chapter>\z@ \@arabic\c@chapter.\fi \@arabic\c@equation}
\renewcommand \thefigure
     {\ifnum \c@chapter>\z@ \figurename~\@arabic\c@chapter.\fi \@arabic\c@figure}
\def\fnum@figure{\nobreakspace\thefigure}
\renewcommand \thetable
     {\ifnum \c@chapter>\z@ \tablename~\@arabic\c@chapter.\fi \@arabic\c@table}
\def\fnum@table{\nobreakspace\thetable}

\def\@citex[#1]#2{%
  \let\@citea\@empty
  \@cite{\@for\@citeb:=#2\do
    {\@citea\def\@citea{,}%
     \edef\@citeb{\expandafter\@firstofone\@citeb\@empty}%
     \if@filesw\immediate\write\@auxout{\string\citation{\@citeb}}\fi
     \@ifundefined{b@\@citeb}{\mbox{\reset@font\bfseries ?}%
       \G@refundefinedtrue
       \@latex@warning
         {Citation `\@citeb' on page \thepage \space undefined}}%
       {\hbox{\csname b@\@citeb\endcsname}}}}{#1}}

\RequirePackage{files/picins}
\newcommand\Biodata[1]{%-----------
		\cleardoublepage
        \phantomsection
		\addcontentsline{toc}{chapter}{BIODATA PENULIS}
		\begin{center}
			{\fontsize{12}{2}\selectfont{\textbf{BIODATA PENULIS}}}\\\vspace{1cm}
		\end{center}
\thispagestyle{fancy}
  \newsavebox{\foto}
  \savebox{\foto}[4cm][b]{\includegraphics[width=4cm,height=6cm,keepaspectratio]{#1}}
  \parpic(4cm,6cm){\usebox\foto}
}

%%%------------- PENYESUAIAN ISTILAH ---------------------------
\renewcommand\contentsname{DAFTAR ISI}
\renewcommand\listfigurename{DAFTAR GAMBAR}
\renewcommand\listtablename{DAFTAR TABEL}
\renewcommand\bibname{DAFTAR PUSTAKA}
\renewcommand\indexname{INDEKS}
\renewcommand\figurename{Gambar}
\renewcommand\tablename{Tabel}
\renewcommand\chaptername{BAB}
\renewcommand\appendixname{Lampiran}

\lefthyphenmin=10
\righthyphenmin=10
\sloppy

\newcommand{\kb}[1]{\left(#1\right)}
%%
%% end of file `Thesis-ITS.cls'.

