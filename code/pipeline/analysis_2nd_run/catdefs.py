"""venue9() and cat() copied verbatim from e18_base.py (so that other scripts can import them without rebuilding the pair table)."""
import re
normt = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip() if isinstance(t, str) else ""
VR = [("VLDB Journal", r"vldb journal|vldb j\b"), ("TODS", r"transactions on database systems"), ("PODS", r"principles of database"), ("ICDT", r"database theory"),
      ("EDBT", r"extending database technology"), ("CIDR", r"innovative data systems"), ("SIGMOD", r"sigmod|management of data"),
      ("VLDB", r"very large data|vldb|proceedings of the vldb endowment|pvldb"), ("ICDE", r"(?<!knowledge and )data engineering")]
AB = {"sigmod": "SIGMOD", "vldb": "VLDB", "pvldb": "VLDB", "icde": "ICDE", "edbt": "EDBT", "cidr": "CIDR", "pods": "PODS", "icdt": "ICDT", "tods": "TODS"}
def venue9(s):
    if not isinstance(s, str): return None
    s = s.lower()
    m0 = re.match(r"^\W*([a-z]+)\b(?!\s*(?:j\b|journal))", s)
    if m0 and m0.group(1) in AB and len(s) <= 14: return AB[m0.group(1)]
    if "knowledge and data engineering" in s or "tkde" in s: return None
    for v, rx in VR:
        if re.search(rx, s): return v
CAT = [("Other database/data management", r"data eng\. bull|knowl\. data eng|damon|new hardware|webdb|\bbtw\b|synthesis lectures on data|found\. trends databases|inf\. syst\.|data sci\. eng|\bdebs\b|geoinformatica|\bideas\b|j\. web semant|semantic web|knowledge and data engineering|tkde|dasfaa|cikm|information systems|sigmod record|ssdbm|data & knowledge|data and knowledge engineering|dexa|conceptual modeling|\bsstd\b|bncod|database and expert|data engineering bulletin|distributed and parallel databases|journal on data semantics"),
       ("Data mining, web and IR", r"recsys|data min\. knowl\. discov|inf\. process\. manag|sigkdd explorations|\bkdd\b|knowledge discovery|\bicdm\b|data mining|world wide web|web conference|\bwww\b|sigir|information retrieval|wsdm|information processing and management"),
       ("Machine learning, AI, NLP, vision", r"mach\. learn\. res|pattern anal\. mach|neurocomputing|knowl\. based syst|expert syst\. appl|icml|machine learning|neurips|\bnips\b|neural information|\baaai\b|\bijcai\b|artificial intelligence|\bjmlr\b|learning representations|iclr|cvpr|computer vision|computational linguistics|\bacl\b|emnlp|naacl|neural computation|\bieee transactions on pattern"),
       ("Theory, algorithms, logic, math", r"j\. acm|theor\. comput\. sci|comput\. syst\. sci|\bkr\b|stoc|focs|foundations of computer science|computational geometry|\bsoda\b|icalp|journal of the acm|\bjacm\b|siam|algorithm|combinatori|theoretical computer|\blics\b|symposium on theory|mathemat|discrete|information and computation|acta informatica|information processing letters|logic|journal of computer and system|complexity"),
       ("Systems, networks, architecture", r"infocom|icdcs|\bndss\b|\bccs\b|security and privacy|communications security|osdi|sosp|eurosys|usenix|sigcomm|nsdi|\bisca\b|asplos|operating systems|computer architecture|podc|networking|transactions on computers|sigops|computer systems|\bfast\b|storage|parallel and distributed|supercomput|\bsc\b|ieee micro|cloud computing|socc")]
CAT2 = [("Statistics, operations research, natural science", r"nucleic acids|statistic|technometrics|biometri|operations research|operational research|management science|physical review|molecular|bioinformatics|psychometrika|annals of|probability|nature|^science$|proceedings of the national academy|social networks|medical|journal of the royal|\bnetworks\b|econometric"),
        ("General CS venues, books and preprints", r"corr|commun\. acm|comput\. surv|ieee access|multimedia|\bchi\b|\bsac\b|bigdata|vis\. comput\. graph|lecture notes|ebooks|springer|elsevier|university press|wiley|communications of the acm|computing surveys|arxiv|^proceedings$|choice reviews|cern document|^computer$|software|programming|\bibm\b|bell system|proceedings of the ieee|computer journal|sigact|sigplan|acm transactions|ieee transactions|pattern recognition|information sciences|information and control|journal of the american society|visualization|scientific and statistical database")]
def cat(s):
    if not isinstance(s, str) or not s.strip(): return "Unknown"
    if venue9(s): return "Nine database venues"
    t = s.lower()
    for name, rx in CAT:
        if re.search(rx, t): return name
    for name, rx in CAT2:
        if re.search(rx, t): return name
    return "Other"
