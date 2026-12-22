"""Asia/Europe constituents for Liao SSRN 7812919 replication.

Asia semiconductor constituents + years are transcribed from paper Table A1
Panel A (top-10 GICS 4530 per country/year). Ticker codes mapped manually and
validated against Yahoo chart metadata names (see audit output).
Asia non-tech = fixed 30 firms from Table A1 Panel B (codes given in paper).
Europe = fixed large-cap list (paper: yearly top-10 semi/non-tech across 15
countries; fixed list is our documented approximation).
Years are inclusive ranges as (start, end) tuples.
"""

# (country, company, yahoo_ticker, [(start_year, end_year), ...], note)
ASIA_SEMI = [
    # Taiwan (.TW; TPEx names also .TW on Yahoo)
    ("TW", "Taiwan Semiconductor Mfg", "2330.TW", [(2010, 2025)], ""),
    ("TW", "MediaTek", "2454.TW", [(2010, 2025)], ""),
    ("TW", "ASE Technology Holding", "3711.TW", [(2018, 2025)], "ASE entity; pre-2018 code 2311"),
    ("TW", "Advanced Semiconductor Eng (old)", "2311.TW", [(2010, 2017)], "delisted 2018 merger; FinMind fill"),
    ("TW", "Inotera Memories", "3474.TW", [(2010, 2011), (2014, 2016)], "delisted; FinMind fill"),
    ("TW", "United Microelectronics", "2303.TW", [(2010, 2025)], ""),
    ("TW", "Nanya Technology", "2408.TW", [(2010, 2011), (2013, 2024)], ""),
    ("TW", "Siliconware Precision", "2325.TW", [(2010, 2018)], "delisted 2018 merger; FinMind fill"),
    ("TW", "Novatek Microelectronics", "3034.TW", [(2010, 2017), (2019, 2025)], ""),
    ("TW", "Powertech Technology", "6239.TW", [(2010, 2013), (2017, 2017)], ""),
    ("TW", "Formosa Sumco Technology", "3532.TW", [(2010, 2010)], ""),
    ("TW", "Macronix International", "2337.TW", [(2011, 2012)], ""),
    ("TW", "Radiant Opto-Electronics", "6176.TW", [(2012, 2013)], ""),
    ("TW", "Kinsus Interconnect", "3189.TW", [(2012, 2013)], ""),
    ("TW", "Vanguard International Semi", "5347.TWO", [(2014, 2023), (2025, 2025)], ""),
    ("TW", "Hermes Microvision", "3658.TW", [(2014, 2016)], "acquired by ASML 2016; FinMind fill"),
    ("TW", "Realtek Semiconductor", "2379.TW", [(2017, 2017), (2019, 2025)], ""),
    ("TW", "GlobalWafers", "6488.TWO", [(2018, 2024)], ""),
    ("TW", "Win Semiconductors", "3105.TWO", [(2018, 2018), (2020, 2021)], ""),
    ("TW", "Winbond Electronics", "2344.TW", [(2018, 2019)], ""),
    ("TW", "Powerchip Semiconductor Mfg", "6770.TW", [(2022, 2023)], "relisted 2021"),
    ("TW", "eMemory Technology", "3529.TWO", [(2024, 2025)], ""),
    ("TW", "Global Unichip", "3443.TW", [(2024, 2024)], ""),
    ("TW", "Jentech Precision", "3653.TW", [(2025, 2025)], ""),
    ("TW", "Hon Precision", "3131.TWO", [(2025, 2025)], ""),
    # Japan (.T)
    ("JP", "Tokyo Electron", "8035.T", [(2010, 2025)], ""),
    ("JP", "Advantest", "6857.T", [(2010, 2025)], ""),
    ("JP", "Renesas Electronics", "6723.T", [(2010, 2025)], ""),
    ("JP", "Rohm", "6963.T", [(2010, 2025)], ""),
    ("JP", "Disco", "6146.T", [(2010, 2025)], ""),
    ("JP", "Screen Holdings", "7735.T", [(2010, 2025)], ""),
    ("JP", "Sumco", "3436.T", [(2010, 2024)], ""),
    ("JP", "Elpida Memory", "6667.T", [(2010, 2012)], "bankrupt/delisted; Yahoo 404 expected"),
    ("JP", "Shinko Electric Industries", "6967.T", [(2010, 2017), (2021, 2025)], "delisted 2025 (JIC buyout)"),
    ("JP", "Ulvac", "6728.T", [(2010, 2011), (2016, 2021), (2023, 2023)], ""),
    ("JP", "Tokyo Seimitsu", "7729.T", [(2012, 2013), (2015, 2019)], ""),
    ("JP", "Nuflare Technology", "6256.T", [(2013, 2014)], ""),
    ("JP", "Micronics Japan", "6871.T", [(2014, 2014)], "code to validate"),
    ("JP", "Sanken Electric", "6707.T", [(2015, 2015)], ""),
    ("JP", "Japan Material", "6855.T", [(2018, 2018), (2020, 2020)], ""),
    ("JP", "Lasertec", "6920.T", [(2019, 2025)], ""),
    ("JP", "Mitsui High-tec", "6966.T", [(2022, 2022)], ""),
    ("JP", "Kokusai Electric", "6525.T", [(2024, 2025)], ""),
    ("JP", "Kioxia Holdings", "285A.T", [(2025, 2025)], "IPO Dec 2024"),
    # Korea (.KS KOSPI / .KQ KOSDAQ)
    ("KR", "Samsung Electronics", "005930.KS", [(2010, 2014)], "GICS 4530 to Aug 2014 only"),
    ("KR", "SK hynix", "000660.KS", [(2010, 2025)], ""),
    ("KR", "Seoul Semiconductor", "046890.KQ", [(2010, 2021)], "code to validate (009150 is Samsung Electro-Mechanics)"),
    ("KR", "Jusung Engineering", "036930.KQ", [(2010, 2011), (2024, 2025)], ""),
    ("KR", "Duksan Hi-Metal", "077360.KQ", [(2010, 2014)], ""),
    ("KR", "ELK Corporation", "094190.KQ", [(2010, 2010)], "code to validate"),
    ("KR", "L&F", "066970.KS", [(2010, 2010)], ""),
    ("KR", "Hansol Technics", "004710.KS", [(2010, 2011), (2016, 2016)], ""),
    ("KR", "Simmtech Holdings", "036710.KQ", [(2010, 2010)], "code/date to validate"),
    ("KR", "KC Corporation", "029460.KQ", [(2010, 2010), (2017, 2017)], "code to validate"),
    ("KR", "EO Technics", "039030.KQ", [(2011, 2011), (2013, 2022), (2024, 2025)], ""),
    ("KR", "Woongjin Energy", "103130.KS", [(2011, 2011)], "delisted; Yahoo may 404"),
    ("KR", "LX Semicon", "108320.KS", [(2011, 2016), (2018, 2019), (2022, 2024)], ""),
    ("KR", "Melfas", "096640.KS", [(2011, 2013)], ""),
    ("KR", "Wonik IPS", "240810.KQ", [(2012, 2025)], ""),
    ("KR", "Gemvax & Kael", "082270.KQ", [(2012, 2013), (2015, 2016), (2020, 2020)], ""),
    ("KR", "ICD", "040910.KQ", [(2012, 2012)], ""),
    ("KR", "SFA Semicon", "036540.KQ", [(2012, 2012)], ""),
    ("KR", "Iljin Display", "020760.KQ", [(2013, 2014)], "code to validate"),
    ("KR", "Lumens", "038060.KQ", [(2014, 2014)], ""),
    ("KR", "Eugene Technology", "084370.KQ", [(2014, 2015)], ""),
    ("KR", "Hanmi Semiconductor", "042700.KS", [(2015, 2015), (2022, 2025)], ""),
    ("KR", "Koh Young Technology", "098460.KQ", [(2015, 2022)], ""),
    ("KR", "Leeno Industrial", "058470.KQ", [(2015, 2025)], ""),
    ("KR", "DB HiTek", "000990.KS", [(2016, 2017), (2019, 2025)], ""),
    ("KR", "Toptec", "108230.KQ", [(2017, 2018)], ""),
    ("KR", "APS Holdings", "054620.KQ", [(2017, 2017)], ""),
    ("KR", "HD Hyundai", "267250.KS", [(2018, 2018)], "holding co; Compustat GICS 4530 in 2018 per paper"),
    ("KR", "Tokai Carbon Korea", "064760.KQ", [(2018, 2019), (2021, 2023)], "code to validate"),
    ("KR", "RFHIC", "218410.KQ", [(2019, 2021)], ""),
    ("KR", "ITM Semiconductor", "084850.KQ", [(2020, 2021)], ""),
    ("KR", "SK Square", "402340.KS", [(2022, 2023)], ""),
    ("KR", "HPSP", "403870.KQ", [(2023, 2025)], ""),
    ("KR", "Duksan Neolux", "213420.KQ", [(2023, 2023)], ""),
    ("KR", "ISC", "095340.KQ", [(2024, 2025)], ""),
    ("KR", "Techwing", "089030.KQ", [(2025, 2025)], ""),
]

# Fixed non-technology 30 (Table A1 Panel B; codes given in paper)
ASIA_NONTECH_FIXED = [
    ("TW", "Fubon Financial", "2881.TW"), ("TW", "Cathay Financial", "2882.TW"),
    ("TW", "CTBC Financial", "2891.TW"), ("TW", "Mega Financial", "2886.TW"),
    ("TW", "Formosa Plastics", "1301.TW"), ("TW", "Nan Ya Plastics", "1303.TW"),
    ("TW", "China Steel", "2002.TW"), ("TW", "Uni-President", "1216.TW"),
    ("TW", "Chunghwa Telecom", "2412.TW"), ("TW", "Taiwan Cement (TCC)", "1101.TW"),
    ("JP", "Toyota Motor", "7203.T"), ("JP", "Mitsubishi UFJ", "8306.T"),
    ("JP", "NTT", "9432.T"), ("JP", "Takeda", "4502.T"),
    ("JP", "Mitsubishi Corp", "8058.T"), ("JP", "Fast Retailing", "9983.T"),
    ("JP", "Japan Tobacco", "2914.T"), ("JP", "KDDI", "9433.T"),
    ("JP", "Tokio Marine", "8766.T"), ("JP", "Seven & i", "3382.T"),
    ("KR", "Hyundai Motor", "005380.KS"), ("KR", "KB Financial", "105560.KS"),
    ("KR", "Shinhan Financial", "055550.KS"), ("KR", "POSCO Holdings", "005490.KS"),
    ("KR", "KEPCO", "015760.KS"), ("KR", "SK Telecom", "017670.KS"),
    ("KR", "KT&G", "033780.KS"), ("KR", "Kia", "000270.KS"),
    ("KR", "Hyundai Mobis", "012330.KS"), ("KR", "LG H&H", "051900.KS"),
]
# Note: Samsung Electronics is in fixed-43 semi (13) in paper Panel B, but in
# main portfolios only to 2014; download once, flag in constituents file.

EUROPE_SEMI_FIXED = [
    ("NL", "ASML", "ASML.AS"), ("NL", "ASM International", "ASM.AS"),
    ("NL", "BESI", "BESI.AS"), ("DE", "Infineon", "IFX.DE"),
    ("DE", "Aixtron", "AIXA.DE"), ("DE", "Siltronic", "WAF.DE"),
    ("FR", "STMicroelectronics", "STMPA.PA"), ("FR", "Soitec", "SOI.PA"),
    ("IT", "STMicroelectronics (Milan)", "STMMI.MI"),
]
EUROPE_NONTECH_FIXED = [
    ("CH", "Nestle", "NESN.SW"), ("CH", "Roche", "RO.SW"), ("CH", "Novartis", "NOVN.SW"),
    ("GB", "Shell", "SHEL.L"), ("GB", "AstraZeneca", "AZN.L"), ("GB", "HSBC", "HSBA.L"),
    ("GB", "Unilever", "ULVR.L"), ("GB", "BP", "BP.L"), ("GB", "GSK", "GSK.L"),
    ("GB", "Rio Tinto", "RIO.L"), ("DE", "SAP", "SAP.DE"), ("DE", "Siemens", "SIE.DE"),
    ("DE", "Allianz", "ALV.DE"), ("DE", "Deutsche Telekom", "DTE.DE"),
    ("FR", "LVMH", "MC.PA"), ("FR", "L'Oreal", "OR.PA"), ("FR", "TotalEnergies", "TTE.PA"),
    ("FR", "Sanofi", "SAN.PA"), ("FR", "BNP Paribas", "BNP.PA"),
    ("DK", "Novo Nordisk", "NOVO-B.CO"), ("SE", "Atlas Copco", "ATCO-A.ST"),
    ("ES", "Iberdrola", "IBE.MC"), ("IT", "Enel", "ENEL.MI"), ("NL", "ING", "INGA.AS"),
]
