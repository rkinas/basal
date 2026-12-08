"""Fact injection: helper facts computed from a Polish state and appended to it, so the
model reads the arithmetic instead of doing it. The same function runs in training (on 50% of items) and in the
engine (`"facts": "auto"`), so the model works with or without them. Only arithmetic and calendar facts are added —
never a rule or an answer:
  - every date in the text: weekday, and whether it is a Saturday or a statutory day off (with the holiday name);
  - day gaps between consecutive dates (in order of appearance);
  - "today minus N days" for "N dni temu" when the text states today's date;
  - date + duration for the durations the text mentions ("14 dni", "2 tygodnie", "6 miesięcy", "5 lat"), for the
    first dates (calendar arithmetic only: no shifting for days off — that is a rule);
  - net/gross amounts for the VAT rates mentioned (23%, 8%, 5%), for the first amounts in zł; an amount
    without a thousands separator ("2026,00 zł") is read whole, an exchange rate ("kurs … 4,31 zł") is skipped, and a
    percentage is a VAT rate only with "VAT" / "podatek od towarów" in its sentence (not "5% wartości sporu").
Money arithmetic, appended after the date, duration and VAT lines above (those lines are always kept; money
calculations and comparisons fill only the remaining room up to MAX_TOTAL lines in all):
  - an amount in euro × the exchange rate the text states ("2 000 000 euro × 4,3770 zł = 8 754 000,00 zł"); with
    several different rates only where the sentence of the euro amount names exactly one;
  - budget minus what was spent ("budżet 5 000,00 zł − wykorzystano 3 750,00 zł = 1 250,00 zł");
  - quantity × unit price ("3 × 465,50 zł = 1 396,50 zł") and the total of the lines of one list;
  - a quantity-tiered price list: the tier the ordered quantity falls in and its value ("20 ≤ 98 ≤ 99; 98 × 156,60 zł
    = 15 346,80 zł"), plus the delivery fee the text names ("15 346,80 zł + 39,00 zł = 15 385,80 zł");
  - net/gross of the amounts the text labels "netto"/"brutto" (and of computed totals), for the one VAT rate stated,
    where the VAT line above does not already give it ("26 016,26 zł netto × 1,23 = 32 000,00 zł brutto");
  - comparisons of those amounts with each other and with the other zł amounts of the text (at most MAX_COMPARE;
    unit prices, fees, rates and the operands of a remainder are left out): "9 654 410,27 zł > 8 754 000,00 zł".
    Symbols only (>, <, =): never "przekracza", "mieści się", "w terminie" — which amount matters is the model's call.

  from basal.facts import inject
  state2 = inject(state)              # the same function adds the facts in training
"""
import re
from bisect import bisect_left, bisect_right
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal, localcontext

MONTHS = ["stycznia", "lutego", "marca", "kwietnia", "maja", "czerwca", "lipca", "sierpnia", "września",
          "października", "listopada", "grudnia"]
_MONTHS_NOM = ("styczeń", "luty", "marzec", "kwiecień", "maj", "czerwiec",
               "lipiec", "sierpień", "wrzesień", "październik", "listopad", "grudzień")
WEEKDAYS = ["poniedziałek", "wtorek", "środa", "czwartek", "piątek", "sobota", "niedziela"]
HEADER = "Fakty pomocnicze (wyliczone automatycznie, bez oceny prawnej):"
MAX_DATES, MAX_DURATIONS, MAX_AMOUNTS = 6, 3, 3
MAX_CHARS = 1_000_000  # basal-serve's "facts": "auto" reads a state of at most this many characters (HTTP 422 beyond)

DATE_TXT = re.compile(r"\b(\d{1,2}) (" + "|".join(MONTHS) + r") (\d{4})(?!\d)(?: r\.)?")
DATE_NUM = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b")
DATE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
DURATION = re.compile(r"\b(\d{1,3}) (dni|dnia|dzień|tygodni|tygodnie|tydzień|miesięcy|miesiące|miesiąc|lat|lata|rok)\b")
DUR_WORD = re.compile(r"\b(tydzień|tygodnia|miesiąc|miesiąca|rok|roku)\b")
YEAR_BEFORE = re.compile(r"\d{4}(?:-\d{2}-\d{2})?\s+$")  # "2025 roku", "2025-03-03 roku": part of a date
# "1,5 roku", "2.5 tygodnia", "1/2 roku", "pół roku", "półtora miesiąca": a fraction of the unit, not one (it was read
# as + 1 rok / tydzień / miesiąc)
FRACTION_BEFORE = re.compile(
    r"(?:\d(?:[.,]|\s*[/\u2044\u2215]\s*)\d+|[½¼¾]|(?<!\w)(?:[Pp]ół(?:tora|torej)?|[Ćć]wierć|[Tt]rzy\s+czwarte))\s+$"
)
DUR_ORD_BEFORE = re.compile(r"(?:\d{4}-\d{2}-\d{2}|(?<!\d)(?!1\s+$)\d+\.?|\bdnia)\s+$", re.I)
TEMU_AFTER = re.compile(r"\s+[Tt]emu\b")
AGO = re.compile(r"\b(\d{1,3}) (dni|dzień) temu\b")
TODAY = re.compile(r"\b(?:[Dd]ziś|[Dd]zisiaj)(?:\s+(?:jest|mamy|to))?(?:\s*[,:=(–—-])?\s*")
# every space separator (Unicode Zs: NBSP, the en / em / figure / thin / hair spaces, the narrow NBSP, ...): a
# thousands separator, or the gap between an amount and its currency
ZS = r"[ \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"
_HWS = r"[\t \u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"
_HWS_CHARS = frozenset("\t \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000")
DUR_CTX_BEFORE = re.compile(
    r"\b(?:w" + _HWS + r"+(?:terminie|ciągu|okresie)"
    r"|(?:po|przed)" + _HWS + r"+upływ(?:ie|em)"
    r"|(?:na|przez)" + _HWS + r"+okres"
    r"|przez|na|za|po|o|od|do|termin(?:ie|u)?|okres(?:ie|u)?|jed(?:en|nego)):?"
    r"(?:" + _HWS + r"+(?:1|jed(?:en|nego)))?" + _HWS + r"+\Z",
    re.I,
)
DUR_YEAR_AFTER = re.compile(
    _HWS + r"+(?:19|20)\d{2}\b(?![,.]\d|" + _HWS + r"*(?:zł\b|PLN\b|EUR\b|euro\b|€|USD\b|CHF\b|GBP\b|\$|£"
    r"|netto\b|brutto\b|osób\b|osoby\b|osoba\b|klient\w*|uczni\w*|pracowni\w*|użytkowni\w*|mieszkańc\w*"
    r"|szt\.?|tys\.?|mln\.?|mld\.?))",
    re.I,
)
DUR_MONTH_AFTER = re.compile(_HWS + r"+(?:" + "|".join((*MONTHS, *_MONTHS_NOM)) + r")\b", re.I)
_DUR_NA_BEFORE = re.compile(r"\bna" + _HWS + r"+\Z", re.I)
# Not the start of an amount: a digit group whose group before it is itself a group of the same run ("… 111 111").
# The run's earlier group reads the same groups to the same end, so the amount was found there or does not exist;
# without this, every group of a long run with no "zł" after it rescanned the run to its end (quadratic: 40 kB of
# "111 " took 14 s).
IN_RUN = r"(?!(?<=" + ZS + r"\d{3}" + ZS + r")\d{3})"  # (every pattern's groups: ZS)
AMOUNT = re.compile(r"(?<![\d,.'’])\b(" + IN_RUN + r"\d{1,3}(?:" + ZS + r"\d{3})+(?:,\d{2})?"
                    r"|\d{1,3}(?:\.\d{3})+(?:,\d{2})?|\d+(?:,\d{2})?)" + ZS + r"zł\b")
VAT = re.compile(r"(?<![\d,.'’])\b(23|8|5)" + ZS + r"?%")
VAT_PCT = re.compile(r"(?<![\d,.'’])\b(\d{1,3}(?:[.,]\d+)?)" + ZS + r"?%")
VAT_SUPPORTED = frozenset({23, 8, 5})
VAT_CTX = re.compile(r"\bVAT\b|\bpodat\w* od towarów")
DISCOUNT_NEAR = re.compile(r"\b(?:rabat\w*|zniżk\w*|upust\w*)\b", re.I)
VAT_AFTER_WORDS = frozenset({
    "i", "usług", "wynosi", "wynosił", "wyniosła", "wyniósł", "to", "jest", "był", "była",
    "w", "wysokości", "stawka", "stawki", "stawką", "stawce", "stawkę",
    "podstawowa", "podstawowej", "podstawową", "obniżona", "obniżonej", "obniżoną",
    "preferencyjna", "preferencyjnej", "preferencyjną", "zerowa", "zerowej",
    "według", "wg", "o", "z", "ze", "na", "do", "dla", "od", "równy", "równa", "równą",
    "oraz", "lub", "albo", "czy", "bądź", "wynoszący", "wynoszącą", "objęty", "objęta", "objęte",
    "opodatkowany", "opodatkowana", "opodatkowane", "naliczony", "należny",
})
VAT_BEFORE_WORDS = frozenset({
    "podatek", "podatku", "podatkiem", "stawka", "stawki", "stawką", "stawce",
    "i", "oraz", "lub", "albo", "czy", "bądź",
})
VAT_BEFORE_CONJ = frozenset({"i", "oraz", "lub", "albo", "czy", "bądź"})
VAT_AFTER_PREP = re.compile(r"\b(?:dla|od)\b" + _HWS + r"*\Z", re.I)
VAT_AFTER_JOIN = re.compile(r"(?:\b(?:i|oraz|lub|albo|czy|bądź)\b|%)" + _HWS + r"*,?" + _HWS + r"*\Z", re.I)
VAT_JOIN_OK = re.compile(
    r"(?:" + _HWS + r"*(?:[,;.)\]!?\n:]|[–—](?!\d)|-(?!\w)|\Z|\()"
    r"|" + _HWS + r"+(?:(?:i|oraz|lub|albo|czy|bądź)" + _HWS + r"+\d{1,2}(?:[.,]\d+)?" + ZS + r"?%"
    r"|(?:na|dla|przy|w|we|do|od|po|za|z|ze|według|wg|netto|brutto"
    r"|dotycz\w*|obowiązuj\w*|obowiązywa\w*|stosuj\w*|stosowan\w*|zastosowan\w*"
    r"|wynos\w*|wyniós\w*|wynios\w*"
    r"|ma|mają|miał[ao]?|miały|jest|są|był[ao]?|były|będzi\w*|będą|może|mogą"
    r"|przysługuj\w*|występuj\w*|obejmuj\w*|objęt\w*|dolicz\w*|nalicz\w*|opodatkowan\w*"
    r"|zależnie|niezależnie|odpowiednio|względnie|ewentualnie|wyłącznie|jedynie|tylko|także|również"
    r"|gdy|jeśli|jeżeli|któr\w*|a|ale|lecz|natomiast)\b))",
    re.I,
)
_VAT_POST_PREP = (
    r"(?:na|dla|przy|w|we|od|do|z|ze|po|wg|według|o|za|bez|przez"
    r"|i|oraz|lub|albo|czy|bądź|a|ale|lecz|natomiast|gdy|jeśli|jeżeli"
    r"|dotycz\w*|obowiązuj\w*|obowiązywa\w*|stosuj\w*|obejmuj\w*|przysługuj\w*|występuj\w*)\b"
)
_VAT_NON_VAT_RATE_NOUN = (
    r"(?:rabat\w*|zniż(?:k\w*|ek)|upust\w*|prowizj\w*|marż\w*|odset(?:k\w*|ek)"
    r"|oprocentowani\w*|roczni\w*|inflacj\w*|ryczałt\w*"
    r"|zaliczk\w*|zaliczek|zadat(?:ek|k\w*)|kaucj\w*"
    r"|kar(?:a|y|ze|ę|ą|om|ami|ach)?|opłat\w*|skład(?:k\w*|ek)"
    r"|podwyż(?:k\w*|ek)|spad(?:ek|k\w*)|wzrost\w*|udział\w*"
    r"|premi(?:a|i|ę|ą|e|om|ami|ach)|bonifikat\w*|narzut\w*"
    r"|wypłat\w*|depozyt\w*|akcyz\w*"
    r"|cł(?:o|a|u|em|ach|om|ami)|ceł"
    r"|podat\w*" + ZS + r"+(?:dochodow\w*|pit|cit|pcc|akcyzow\w*)"
    r"|pcc|pit|cit|stop(?:a|y|ie|ę|ą|om|ami|ach)"
    r"|dopłat\w*|przedpłat\w*|nadpłat\w*|napiw(?:ek|k\w*)|wadium|odszkodowan\w*|potrąceni\w*)"
)
_VAT_NON_VAT_NOUN = (
    r"(?:" + _VAT_NON_VAT_RATE_NOUN
    + r"|klient\w*|zamówie\w*|pozycj\w*|wartoś\w*|kwot\w*"
    + r"|cen(?:a|y|ie|ę|ą|om|ami|ach)?|koszt\w*|sum(?:a|y|ie|ę|ą|om|ami|ach)?|wynagrodzen\w*)\b"
)
_VAT_OPT_MOD = (
    r"(?:(?!(?:na|dla|przy|od|do|z|ze|po|bez|gdy|jeśli|jeżeli)\b)[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]+" + ZS + r"+)?"
)
VAT_NON_VAT_AFTER = re.compile(
    r"(?:" + ZS + r"*(?:[–—:\-]" + ZS + r"*\(?|\()|" + ZS + r"+)"
    + r"(?:" + _VAT_NON_VAT_NOUN
    + r"|" + _VAT_OPT_MOD + r"(?:(?:jako|tytułem|w" + ZS + r"+formie)" + ZS + r"+"
    + r"(?:[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]+" + ZS + r"+)?" + _VAT_NON_VAT_NOUN
    + r"|w" + ZS + r"+skali" + ZS + r"+roku\b)"
    + r"|(?!" + _VAT_POST_PREP + r")[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]+" + ZS + r"+" + _VAT_NON_VAT_NOUN
    + r")",
    re.I,
)
_VAT_JOIN_PRED = re.compile(
    r"(?:" + _HWS + r"*[–—:\-(]" + _HWS + r"*(?:to" + _HWS + r"+)?|" + _HWS + r"+)"
    r"(?:jest|są|był[ao]?|były|będzi\w*|będą|może|mogą|ma|mają|miał[ao]?|miały"
    r"|wynos\w*|wyniós\w*|wynios\w*|dolicz\w*|nalicz\w*|stanowi\w*|to)\b",
    re.I,
)
_VAT_TAIL_NON_VAT_PREP = re.compile(
    r"\b(?:od|dla|na|przy|bez|po|przed|z|ze|odliczeni\w*|uwzględnieni\w*|przypadk\w*|razie|wobec)" + ZS + r"+\Z",
    re.I,
)
_VAT_PER_YEAR = re.compile(r"\bw" + ZS + r"+skali" + ZS + r"+roku\b", re.I)
VAT_BEFORE_NON_VAT = re.compile(r"\b" + _VAT_NON_VAT_RATE_NOUN + r"\b", re.I)
VAT_ATTACH_LINK = re.compile(
    r"\+|\b(?:z|ze|plus|zawiera\w*|obejmuj\w*|objęt\w*|dolicz\w*|powiększon\w*|wraz|opodatkowan\w*|stawk\w*)\b",
    re.I,
)
_VAT_NEG_PRED = (
    r"(?:\bnie" + ZS + r"+(?:dotyczy|obowiązuje|ma" + ZS + r"+zastosowania|stosuje" + ZS + r"+się|przysługuje|występuje)\b"
    r"|\bwyłączon\w*\b)"
)
VAT_RATE_NEG_AFTER = re.compile(
    r"(?:(?:" + _HWS + r"+(?!(?:a|ale|lecz|natomiast|i|oraz|lub)\b)[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]+){0,3}"
    + _HWS + r"+" + _VAT_NEG_PRED
    + r"|" + _HWS + r"*\(" + _HWS + r"*" + _VAT_NEG_PRED + _HWS + r"*\))",
    re.I,
)
VAT_RATE_NEG_BEFORE = re.compile(
    r"(?:\bnie" + ZS + r"+(?:dotyczy|obowiązuje|ma" + ZS + r"+zastosowania|stosuje" + ZS + r"+się|przysługuje)\b"
    r"|\b(?:a" + ZS + r"+)?nie" + ZS + r"+(?:stawk\w*" + ZS + r"+(?:obniżon\w*" + ZS + r"+|preferencyjn\w*" + ZS + r"+)?)?\Z)",
    re.I,
)
_VAT_CONJ_SEP = re.compile(r"\b(?:i|oraz|lub|albo|czy|bądź)\b", re.I)
_VAT_RATE_IN_BETWEEN = re.compile(r"(?<![\d,.'’])\b\d{1,2}(?:[.,]\d+)?" + ZS + r"?%(?:\s*,)?")
_VAT_RATE_IN_BEFORE = re.compile(r"(?:,\s*)?(?<![\d,.'’])\b\d{1,2}(?:[.,]\d+)?" + ZS + r"?%")

# money arithmetic
MAX_TOTAL, MAX_COMPARE, MAX_PLAIN, MAX_EURO = 12, 6, 3, 3
AMT = IN_RUN + r"\d{1,3}(?:" + ZS + r"\d{3})*(?:,\d{2})?"
STATED = re.compile(r"(?<![\d,.'’])\b(" + IN_RUN + r"\d{1,3}(?:" + ZS + r"\d{3})+(?:,\d{2})?"
                    r"|\d{1,3}(?:\.\d{3})+(?:,\d{2})?|\d+(?:,\d{2})?)" + ZS + r"?(?:zł|PLN)\b")
# (a dot-thousands amount, 14.500 euro, is read whole as STATED reads one in zł; before, the group after its last dot
# was read alone, 500 euro; a dot before 1, 2 or 4+ digits is no thousands separator, so 14.5 euro gives no amount)
EURO_AMT = (r"(?<![\d,'’])(?<!\d\.)\b(" + IN_RUN + r"\d{1,3}(?:" + ZS + r"\d{3})*(?:,\d{1,2})?|\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?)"
            + ZS + r"?(?:euro\b|EUR\b|€)")
EURO = re.compile(EURO_AMT)
RATE = r"(\d{1,2},\d{2,4})" + ZS + r"?(?:zł|PLN)\b"
RATE_ANY = re.compile(r"(?<![\d,'’])\b" + RATE)
RATE_PER = re.compile(r"(?<![\d,'’])\b" + RATE + ZS + r"?(?:\b[Zz]a|/)" + ZS + r"?(?:1" + ZS + r"?)?(?:euro\b|EUR\b|€)")
RATE_DENOM = re.compile(ZS + r"?(?:\bza\b|/)" + ZS + r"?", re.I)
RATE_ONE_EUR = re.compile(r"(?:1(?:" + ZS + r"+|(?=(?:euro\b|EUR\b|€)))|jedn(?:o|ego)" + ZS + r"+)?(?:euro\b|EUR\b|€)")
NON_EUR_CURR = re.compile(
    r"\b(?:USD|CHF|GBP|JPY|CZK|NOK|SEK|DKK|CAD|AUD|HUF|UAH|CNY|RUB|TRY)\b"
    r"|(?i:\b(?:usd|chf|gbp|dolar\w*|frank(?:a|u|i|iem|ów|om|ami|ach)?|funt\w*|funci\w*)\b)|[$£¥]"
)
EUR_NAMED = re.compile(r"\b(?:euro|EUR)\b|€", re.I)
RATE_EUR_PRE = re.compile(r"(?:\bza" + ZS + r"+|/" + ZS + r"*)\Z", re.I)
RATE_EQ = re.compile(r"(?<![\d,.'’])(?<!\d" + ZS + r")\b1" + ZS + r"?(?:euro\b|EUR\b|€)" + ZS + r"?=" + ZS + r"?" + RATE)
EURO_X_RATE = re.compile(EURO_AMT + ZS + r"?[×*]" + ZS + r"?" + RATE)
KURS = re.compile(r"\b[Kk]urs(?:u|em|ie)?\b")
RATE_WORDS = frozenset({
    "średni", "średniego", "średnim", "nbp", "eur", "euro", "pln", "zł",
    "waluty", "walutowy", "wymiany", "przeliczeniowy", "przeliczenia",
    "sprzedaży", "kupna", "rynkowy", "rynkowym", "bankowy", "oficjalny",
    "obowiązujący", "ogłoszony", "ogłoszonego",
    "wynosi", "wynosił", "wyniosła", "wyniósł", "to", "jest", "był", "równy", "równym",
    "ten", "tego", "tym", "do", "na", "z", "za", "po", "od", "w",
    "dnia", "dniu", "dzień", "r", "wg", "według", "1", "jednego", "jedno",
})
BOUND = re.compile(
    r"[;!?](?=\s+[A-ZĄĆĘŁŃÓŚŹŻ„\"(])"
    r"|\.(?=\s+[A-ZĄĆĘŁŃÓŚŹŻ„\"])(?!(?<=(?i:\bproc)\.)\s+VAT\b)"
    r"|(?<!(?i:\bszt))(?<!(?i:\bop))(?<!(?i:\bopak))(?<!(?i:\bkpl))(?<!(?i:\begz))"
    r"(?<!(?i:\bgodz))(?<!(?i:\busł))(?<!(?i:\bos))(?<!(?i:\bmies))(?<!(?i:\btyg))"
    r"(?<!(?i:\btys))(?<!(?i:\bmln))(?<!(?i:\bmld))(?<!(?i:\bproc))\.(?=\s+\()"
    r"|\n"
)
LABEL = re.compile(ZS + r"?\(?(netto|brutto)\b")
BUDGET = re.compile(r"\b[Bb]udżet\w*")
BUDGET_DELTA = re.compile(r"\b[Oo](?:\s+(?:kwotę|sumę|około|ok\.|ponad|blisko|prawie))?\s+\Z")
BUDGET_CHANGE = re.compile(r"\b(?:zwiększ|zmniejsz|powiększ|pomniejsz|przekrocz|zasil|obniż|podniesi|podwyższ)", re.I)
BUDGET_TO = re.compile(r"\bdo(?:\s+(?:kwoty|sumy|wysokości|poziomu))?\s+\Z", re.I)
BUDGET_SCALE = re.compile(r"\d\s*(?:tys|mln|mld|tysiąc\w*|tysięc\w*|milion\w*|miliard\w*)\b", re.I)
BUDGET_SCALE_AMT = re.compile(
    r"\d\s*(?:tys\.?|mln\.?|mld\.?|tysiąc\w*|tysięc\w*|milion\w*|miliard\w*)\s*(?:zł|PLN)\b", re.I
)
POST_NEG = re.compile(
    r"\b(?:nie|mniej|więcej\s+niż|ponad|powyżej|poniżej|około|prawie|niemal|blisko|niecał\w*|"
    r"(?:co\s+)?najmniej|(?:co\s+)?najwyżej|przynajmniej|maksymalnie|minimalnie|przeszło|niespełna|max|maks)\b"
    r"|\b(?:ok|max|maks)\.",
    re.I,
)
NESTED_SPEND = re.compile(
    r"\b(?:w\s+tym(?!\s+(?:roku|miesiącu|tygodniu|kwartale|okresie|celu|zakresie|dniu)\b)|z\s+czego|z\s+tego)\b",
    re.I,
)
SPEND_NON_TOTAL_PRE = re.compile(
    r"(?:[×*]|(?<=\d)[xX]|(?:\b[xX]|\bpo)" + _HWS + r"+|\d" + _HWS + r"*[-\u2013\u2014\u2212]"
    r"|\d" + _HWS + r"+do" + _HWS + r"+)" + _HWS + r"*\Z",
    re.I,
)
SPEND_RANGE_AFTER = re.compile(
    r"(?:" + _HWS + r"*\(?(?:netto|brutto)\)?)?" + _HWS + r"*(?:[×*]|(?<!\w)[xX])" + _HWS + r"*\d",
    re.I,
)
_SPEND_REL_AFTER = re.compile(
    r"(?:" + _HWS + r"*\((?:netto|brutto)\)|" + _HWS + r"+(?:netto|brutto))?"
    + _HWS + r"+(?:więcej|mniej|za" + _HWS + r"+dużo|za" + _HWS + r"+mało|ponad)\b",
    re.I,
)
_NON_PLN_CURR = (
    r"(?:(?<![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż])(?:"
    r"(?:EUR|USD|CHF|GBP|JPY|CZK|NOK|SEK|DKK|CAD|AUD|HUF|UAH|CNY|RUB|TRY)\b"
    r"|(?i:(?:euro|eur|usd|chf|gbp|dolar\w*|frank(?:a|u|i|iem|ów|om|ami|ach)?|funt\w*|funci\w*)\b))"
    r"|[$£€¥])"
)
_NON_PLN_AMT = re.compile(
    r"\d" + _HWS + r"*(?:(?i:(?:tys\.?|mln\.?|mld\.?|tysiąc\w*|tysięc\w*|milion\w*|miliard\w*))" + _HWS + r"+)?"
    + _NON_PLN_CURR
    + r"|(?:[$£€¥]|\b(?:EUR|USD|CHF|GBP|JPY|CZK|NOK|SEK|DKK|CAD|AUD|HUF|UAH|CNY|RUB|TRY)\b)" + _HWS + r"*\d"
)
_SPEND_RECUR_CLAUSE = re.compile(
    r"\b(?:miesięcznie|rocznie|tygodniowo|dziennie|codziennie|kwartalnie|godzinowo|dobowo"
    r"|co" + _HWS + r"+(?:miesiąc|tydzień|dzień|rok|kwartał|godzinę|dobę))\b",
    re.I,
)
_SPEND_MONTH_NAME = "(?:" + "|".join((*MONTHS, *_MONTHS_NOM)) + r")\b"
_SPEND_UNIT_SG = (
    r"(?:szt\.?|sztuk[ęi]|kg|kilogram|km|kilometr|op\.?|opak\.?|kpl\.?|osob[ęy]|os\.?"
    r"|ton[ęy]|t\.?|m[23²³]|metr|pracownika|uczestnika|ucznia|klienta|egz\.?|egzemplarz)"
)
_CHAIN_MUL_BEFORE = re.compile(
    r"\d(?:" + _HWS + r"*[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]{1,16}\.?(?:" + _HWS + r"+[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]{1,16}\.?)?)?"
    + _HWS + r"*(?:[×*]|(?<![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż])[xX](?![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]))" + _HWS + r"*\Z"
)
W_TYM = re.compile(r"\bw\s+tym\b", re.I)
# (also capitalised, as a sentence starts: "Wykorzystano 3 000 zł." was skipped; the fact writes the verb in lower case)
USED = re.compile(r"\b([Ww]ykorzystano|[Ww]ydano|[Ww]ydatkowano|[Zz]użyto|[Zz]aangażowano|[Rr]ozdysponowano)\b")
NEG_BEFORE = re.compile(
    r"\b[Nn]ie(?:\s+(?!(?:i|a|ale|lecz|oraz|natomiast|jednak|że|gdy|bo|ponieważ)\b)"
    r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]+){0,3}\s+\Z"
)
UNIT = r"(?:szt\.|sztuk[ia]?|usł\.|godz\.|kg|op\.|opak\.|kpl\.|os\.)"
PRODUCT = re.compile(r"(?<![\d,'’])(?<!\d" + ZS + r")(?<!\d\.)\b(\d{1,4})" + ZS + r"?(?:" + UNIT + ZS + r"?)?×" + ZS + r"?(?=\d)")
TIER = re.compile(r"(?<![\d,'’])(?<!\d\.)\b(" + AMT + r"|\d{1,3}(?:\.\d{3})+(?:,\d{2})?) zł(?: netto| brutto)?(?: za (?:sztukę|szt\.))?(?: przy (?:zamówieniu|zakupie))?"
                  r" (poniżej|do|od|powyżej|co najmniej|min\.) (\d{1,5})"
                  r"(?: do (\d{1,5})|" + ZS + r"?[–-]" + ZS + r"?(\d{1,5}))? (?:szt\.|sztuk)")
QTY = re.compile(r"(?<![\d,'’])(?<!\d" + ZS + r")(?<!\d\.)\b(\d{1,5})" + ZS + r"(?:szt\.|sztuk[ia]?\b)")
QTY_PRE = ("poniżej ", "od ", "do ", "powyżej ", "najmniej ", "min. ", "po ", "–", "-", "×", "× ")
QTY_PRE_RX = re.compile(
    r"(?:\b(?:poniżej|od|do|powyżej|najmniej|min\.|po)" + _HWS + r"+|[–\-×]" + _HWS + r"*|\b[xX]" + _HWS + r"+|(?<=\d)[xX]" + _HWS + r"*)\Z",
    re.I,
)
EQ_NEXT = re.compile(r"\s*=")  # "1 EUR =": the euro of a rate
TIMES_NEXT = re.compile(ZS + r"?×")  # "5 szt. × 12,00 zł": a product line, not the ordered quantity
FEE = re.compile(r"\b(?:[Dd]ostawa|[Ww]ysyłka|[Tt]ransport|[Pp]rzesyłka|[Kk]oszty? (?:dostawy|wysyłki|transportu|przesyłki))\b")
_FEE_SHIP_WORD = re.compile(r"\b(?:dostaw\w*|wysyłk\w*|przesyłk\w*|transport\w*|kurier\w*)\b", re.I)
FEE_FREE_BEFORE = re.compile(r"\b(?:darmow\w*|bezpłatn\w*|nieodpłatn\w*|gratis)\b", re.I)
FEE_SKIP_BETWEEN = re.compile(r"\b(?:gratis|darmow\w*|bezpłatn\w*|nieodpłatn\w*|wliczon\w*|nie|od|powyżej|poniżej|przy)\b", re.I)
_FEE_BREAK_BETWEEN = re.compile(
    r"[,;]|\b(?:faktur\w*|rachun\w*|paragon\w*|płatnoś\w*|zaliczk\w*|przedpłat\w*|kaucj\w*|wartoś\w*)\b",
    re.I,
)
_FEE_NON_COST_OBJ = re.compile(r"\b(?:towar\w*|zamówieni\w*|zamówie\w*)\b", re.I)
_FEE_COST_WORD = re.compile(r"\b(?:koszt\w*|wynos\w*|wyniósł|wyniosła|opłat\w*|cen\w*)\b", re.I)
FEE_DO_BEFORE = re.compile(r"\bdo(?:\s+(?:kwoty|sumy|wartości|wysokości))?\s+\Z", re.I)
_FEE_DOBA = r"(?:dob(?:[aęyą]|ie|om|ami|ach)|dób)"
_FEE_PER_MOD = r"(?:(?:rozpoczęt\w*|kolejn\w*|następn\w*|dodatkow\w*|pełn\w*)" + ZS + r"+)?"
_FEE_PHYS_UNIT = (
    r"(?:szt\.?|sztuk\w*|kg|kilogram\w*|km|kilometr\w*|op\.?|opak\w*|kpl\.?|komplet\w*"
    r"|palet\w*|paczk\w*|paczek|produkt\w*|egz\.?|egzemplarz\w*|osob\w*|osób|os\.?"
    r"|ton\w*|t\.?|m[23²³]|metr\w*)"
)
_FEE_TIME_UNIT = (
    r"(?:godzin\w*|godz\.?|h|mies\.?|miesi\w*|rok(?:u|iem)?|tyg\.?|tygodni\w*|tydzień|dzień|dnia|dni|"
    + _FEE_DOBA + r")"
)
FEE_PER_UNIT = re.compile(
    r"(?:" + ZS + r"?\(?(?:netto|brutto)\)?)?" + ZS + r"*"
    r"(?:/" + ZS + r"*(?:\d+(?:[.,]\d+)?" + ZS + r"*)?(?:" + _FEE_PHYS_UNIT + r"|" + _FEE_TIME_UNIT
    + r"|m-?c\.?|kwart\.?|kwartał\w*|roczn\w*|dzienn\w*)"
    r"|\b(?:za|od|na)" + ZS + r"+(?:każd\w*" + ZS + r"+" + _FEE_PER_MOD + r"(?:\d+(?:[.,]\d+)?" + ZS + r"+)?"
    + r"|" + _FEE_PER_MOD + r"\d+(?:[.,]\d+)?" + ZS + r"+"
    + r"|(?:rozpoczęt\w*|kolejn\w*|następn\w*|dodatkow\w*|pełn\w*|jedn\w*)" + ZS + r"+)?" + _FEE_PHYS_UNIT
    + r"|\b(?:za|od|na)" + ZS + r"+(?:każd\w*" + ZS + r"+" + _FEE_PER_MOD + r"(?:\d+(?:[.,]\d+)?" + ZS + r"+)?"
    + r"|(?:1|jedn\w*|rozpoczęt\w*|kolejn\w*|następn\w*)" + ZS + r"+)" + _FEE_TIME_UNIT
    + r"|\b(?:za|na)" + ZS + r"+(?:godzin[ęy]|godz\.?|h|" + _FEE_DOBA + r")"
    r"|\bza" + ZS + r"+dzień(?!" + ZS + r"*\d)"
    r"|\b(?:miesięczn\w*|roczn\w*|tygodniow\w*|dzienn\w*|kwartaln\w*))"
    r"(?![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż\d])",
    re.I,
)
_SPEND_PER_UNIT_AFTER = re.compile(
    r"(?:" + _HWS + r"*\((?:netto|brutto)\)|" + _HWS + r"+(?:netto|brutto))?" + _HWS + r"*(?:\(" + _HWS + r"*)?"
    r"(?:/" + _HWS + r"*(?:\d+(?:[.,]\d+)?" + _HWS + r"*)?"
    r"(?:" + _FEE_PHYS_UNIT + r"|" + _FEE_TIME_UNIT + r"|m-?c\.?|kwart\.?|kwartał\w*|roczn\w*|dzienn\w*)"
    r"|\b(?:za|od|na)" + _HWS + r"+każd\w*" + _HWS + r"+" + _FEE_PER_MOD
    + r"(?:\d+(?:[.,]\d+)?" + _HWS + r"+)?(?:" + _FEE_PHYS_UNIT + r"|" + _FEE_TIME_UNIT + r"|kwartał\w*)"
    r"|\b(?:za|od|na)" + _HWS + r"+(?:(?:1|jedn\w*)" + _HWS + r"+)?" + _SPEND_UNIT_SG
    + r"|\b(?:za|od|na)" + _HWS + r"+(?:1|jedn\w*)" + _HWS + r"+(?:" + _FEE_TIME_UNIT + r"|kwartał\w*)"
    r"|\b(?:za|na)" + _HWS + r"+(?:godzin[ęy]|godz\.?|h|" + _FEE_DOBA + r"|tydzień|tyg\.?)"
    r"|\b(?:za|na)" + _HWS + r"+(?:dzień(?!" + _HWS + r"*\d)"
    r"|miesiąc(?!" + _HWS + r"+(?:\d|" + _SPEND_MONTH_NAME + r"))"
    r"|rok(?!" + _HWS + r"+(?:19|20)\d{2}\b)"
    r"|kwartał(?!" + _HWS + r"*(?:\d|[IVX]+\b)))"
    r"|\b(?:miesięczn\w*|roczn\w*|tygodniow\w*|dzienn\w*|kwartaln\w*|godzinow\w*|dobow\w*))"
    r"(?![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż\d])",
    re.I,
)
FEE_RANGE_OR_MUL_AFTER = re.compile(
    r"(?:" + _HWS + r"*\(?(?:netto|brutto)\)?)?" + _HWS + r"*(?:[-\u2013\u2014\u2212]|[×*]|(?<!\w)[xX])" + _HWS + r"*\d",
    re.I,
)
_FEE_NUM_UNIT = (
    r"\d+(?:(?:" + ZS + r"|\.)\d{3})*(?:[.,]\d{1,2})?"
    r"(?:" + _HWS + r"*[-\u2013\u2014]" + _HWS + r"*\d+(?:(?:" + ZS + r"|\.)\d{3})*(?:[.,]\d{1,2})?)?"
    + ZS + r"*(?:(?:tys\.?|mln\.?|mld\.?)" + ZS + r"*)?"
    + r"(?:zł\b|PLN\b|EUR\b|euro\b|€|szt\.(?!\w)|szt\b|sztuk\w*\b"
    + r"|kg\b|g(?![-\w])|km\b|m2\b|m3\b|m²|m³|m(?![-\w])|ton\w*\b|t(?![-\w])|l(?![-\w])"
    + r"|palet\w*\b|paczk\w*\b|paczek\b|opak\.(?!\w)|opakowa\w*\b)"
)
FEE_COND_AFTER = re.compile(
    r"\b(?:darmow\w*|gratis|bezpłatn\w*|nieodpłatn\w*|tylko|poniżej|powyżej"
    r"|przy" + ZS + r"+zamówieni\w*|dla" + ZS + r"+zamówie\w*)\b"
    r"|\bwliczon\w*" + ZS + r"+(?:w|do)" + ZS + r"+(?:cen\w*|kwot\w*|wartoś\w*)\b"
    r"|\bzawart\w*" + ZS + r"+w" + ZS + r"+cen\w*\b"
    r"|\bw" + ZS + r"+cenie(?!" + ZS + r"+(?:netto\b|brutto\b|\d))\b"
    r"|\b(?:ponosi|pokrywa|opłaca|po" + ZS + r"+stronie)" + ZS
    + r"+(?:sprzedaw\w*|sprzedając\w*|dostawc\w*|sklep\w*|nadawc\w*)\b"
    r"|\b(?:od|do|lub|albo|bądź)" + ZS + r"+(?:(?:kwoty|sumy|wartości|wysokości|zamówie\w*)" + ZS + r"+)?" + _FEE_NUM_UNIT
    + r"|\b(?:lub|albo|bądź)" + ZS + r"+(?:osobist\w*" + ZS + r"+)?odbi(?:ór|oru|orem)\b",
    re.I,
)
_ALT_CONJ = re.compile(r"\b(?:lub|albo|bądź)\b", re.I)
_ALT_INTRO = re.compile(r"\b(?:alternatywn\w*|do" + _HWS + r"+wyboru)\b", re.I)
_ALT_LABEL = re.compile(r"\b(?:wariant\w*|opcj\w*|ofert\w*)\b", re.I)
_ADD_CONJ = re.compile(r"\b(?:i|oraz)\b", re.I)
_ALT_SLASH = re.compile(r"(?:" + _HWS + r"*(?:netto|brutto))?" + _HWS + r"*/" + _HWS + r"*", re.I)
_PRICE_UNIT = (
    r"(?:sztuk\w*|szt\.?|kilogram\w*|kg|dag|dkg|mg|ton\w*|tyg\.?|tygodni\w*|tydzień|t\.?"
    r"|litr\w*|ml|l|metr\w*|miesi\w*|mies\.?|m-?c\.?|mm|m[23²³]|m|cm|kilometr\w*|km"
    r"|opak\w*|op\.?|komplet\w*|kpl\.?|palet\w*|paczk\w*|paczek|egzemplarz\w*|egz\.?"
    r"|osob\w*|osób|os\.?|usług\w*|usł\.?|godzin\w*|godz\.?|g|h"
    r"|dzień|dnia|dni|dob\w*|dób|rok(?:u|iem)?)"
)
_QTY_UNIT = (
    r"(?:" + _PRICE_UNIT
    + r"|ha|ar(?:a|y|ów)?|etat\w*|karton\w*|butel\w*|pusz\w*|work\w*|rolk\w*|arkusz\w*"
    r"|par(?:a|y|ę)?|porcj\w*|zeszyt\w*|ryz\w*)(?![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż\d])"
)
_SUB_UNIT = (
    r"(?:/" + _HWS + r"*(?:1" + _HWS + r"*)?|\bza" + _HWS + r"+(?:(?:1|jedn\w*)" + _HWS + r"+)?)"
    + _PRICE_UNIT + r"(?![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż\d])"
)
_SUB_TAX = r"\b(?:netto|brutto)\b"
_SUB_OP = re.compile(
    r"\A(?:" + _SUB_TAX + r"(?:" + _HWS + r"*" + _SUB_UNIT + r")?"
    r"|" + _SUB_UNIT + r"(?:" + _HWS + r"+" + _SUB_TAX + r")?)?"
    + _HWS + r"*(?:\)+" + _HWS + r"*)?"
    r"[-\u2212\u2013]" + _HWS + r"*"
    r"(?:(?:rabat|upust|zniżk\w+|zwrot):?" + _HWS + r"*)?"
    r"(?:\(+" + _HWS + r"*)?\Z",
    re.I,
)
_SUB_DISCOUNT_TAIL = re.compile(
    r"(?:^|" + _HWS + r")[-\u2212\u2013]" + _HWS + r"*(?:rabat|upust|zniżk\w+|zwrot):?"
    + _HWS + r"*(?:\(+" + _HWS + r"*)?\Z",
    re.I,
)
_SUB_WORD = re.compile(
    r"\u2212|\b(?:minus|odjąć|odjęto|odliczono|pomniejszon\w*" + _HWS + r"+o|po" + _HWS + r"+(?:odjęciu|odliczeniu))\b",
    re.I,
)
_MUL_CURR_POST = (
    r"(?:(?:zł|złot\w*|PLN|gr|grosz\w*|EUR|euro|USD|dolar\w*|CHF|frank\w*|GBP|funt\w*|funci\w*)"
    r"(?![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż])|[€$£¥])"
)
_MUL_CURR_PRE = r"(?:[$£€¥]|(?:PLN|EUR|USD|GBP|CHF)\b)"
_OPT_TAX_LABEL = (
    r"(?:" + _HWS + r"*\(" + _HWS + r"*(?:netto|brutto)" + _HWS + r"*\)|" + _HWS + r"+(?:netto|brutto)\b)"
)
_OPT_PER_UNIT = (
    r"(?:" + _HWS + r"*/" + _HWS + r"*(?:1" + _HWS + r"*)?"
    r"|" + _HWS + r"+\bza" + _HWS + r"+(?:(?:1|jedn\w*)" + _HWS + r"+)?)"
    + _PRICE_UNIT + r"(?![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż\d])"
)
_SUB_TAIL_MONEY = (
    r"(?P<amt>" + _MUL_CURR_PRE + _HWS + r"*\d+(?:[.,'’]\d+|" + ZS + r"\d{3})*"
    r"|\d+(?:[.,'’]\d+|" + ZS + r"\d{3})*"
    r"(?:" + _HWS + r"*(?:tys\.?|mln\.?|mld\.?|tysiąc\w*|tysięc\w*|milion\w*|miliard\w*))?"
    + ZS + r"*" + _MUL_CURR_POST + r")"
)
_SUB_TAIL_AMT = re.compile(
    r"(?:\A(?:" + _SUB_TAX + r"(?:" + _HWS + r"*" + _SUB_UNIT + r")?"
    r"|" + _SUB_UNIT + r"(?:" + _HWS + r"+" + _SUB_TAX + r")?)?"
    + _HWS + r"*(?:\)+" + _HWS + r"*)?[-\u2212\u2013]"
    r"|(?:\u2212|\b(?:minus|odjąć|odjęto|odliczono|pomniejszon\w*" + _HWS + r"+o|po" + _HWS + r"+(?:odjęciu|odliczeniu))\b"
    r"|(?:^|" + _HWS + r")[-\u2013]" + _HWS + r"*(?:rabat\w*|upust\w*|zniżk\w*|zwrot\w*)(?::|\b)))"
    + _HWS + r"*(?:(?:rabat\w*|upust\w*|zniżk\w*|zwrot\w*|kwot\w*):?" + _HWS + r"+)?"
    r"(?:\(+" + _HWS + r"*)?" + _SUB_TAIL_MONEY,
    re.I,
)
_MD_EMPHASIS = re.compile(
    r"(?<![0-9A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż*])\*[^\s*](?:[^*\n]*[^\s*])?\*(?![0-9A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż*])"
)
_MUL_OP = re.compile(r"×|(?<!\*)\*(?!\*)|(?<![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż])[xX](?![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż])")
_MUL_QTY_BEFORE = re.compile(
    r"(?:\d|[½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞⅐⅑⅒↉⅟]|\b(?:pół(?:tora|torej)?|ćwierć))"
    r"(?:" + _HWS + r"*" + _QTY_UNIT + r")?"
    r"(?:" + _OPT_TAX_LABEL + r")?"
    r"(?:" + _HWS + r"*\))?"
    + _HWS + r"*\Z",
    re.I,
)
_MUL_PRICE_AFTER = re.compile(
    _HWS + r"*(?:\(" + _HWS + r"*)?(?:[-\u2212\u2013+]" + _HWS + r"*)?(?:\(" + _HWS + r"*)?"
    r"(?:" + _MUL_CURR_PRE + _HWS + r"*(?:[-\u2212\u2013+]" + _HWS + r"*)?\d"
    r"|\d+(?:[.,'’]\d+|" + ZS + r"\d{3})*"
    r"(?:" + _HWS + r"*[/\u2044\u2215]" + _HWS + r"*\d+)?"
    r"(?:" + _HWS + r"*(?:tys\.?|mln\.?|mld\.?|tysiąc\w*|tysięc\w*|milion\w*|miliard\w*))?"
    + ZS + r"*" + _MUL_CURR_POST + r")",
    re.I,
)
_MUL_PRICE_BEFORE = re.compile(
    r"(?:\(" + _HWS + r"*)?"
    r"(?:\d" + ZS + r"*" + _MUL_CURR_POST
    + r"|" + _MUL_CURR_PRE + _HWS + r"*(?:[-\u2212\u2013+]" + _HWS + r"*)?\d+(?:[.,'’]\d+|" + ZS + r"\d{3})*)"
    r"(?:" + _OPT_TAX_LABEL + r"(?:" + _OPT_PER_UNIT + r")?"
    r"|" + _OPT_PER_UNIT + r"(?:" + _OPT_TAX_LABEL + r")?)?"
    r"(?:" + _HWS + r"*\))?"
    r"(?:" + _OPT_TAX_LABEL + r"(?:" + _OPT_PER_UNIT + r")?"
    r"|" + _OPT_PER_UNIT + r"(?:" + _OPT_TAX_LABEL + r")?)?"
    + _HWS + r"*\Z",
    re.I,
)
_MUL_QTY_AFTER = re.compile(
    _HWS + r"*(?:\(" + _HWS + r"*)?(?:[-\u2212\u2013+]" + _HWS + r"*)?"
    r"(?:\d|[½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞⅐⅑⅒↉⅟]|\b(?:pół(?:tora|torej)?|ćwierć)\b)",
    re.I,
)
_SPEND_PART_WORD = (
    r"\b(?:połow(?:a|ę|y|ie)|ćwierć|ułam(?:ek|ka|kiem)|część"
    r"|pół(?!" + _HWS + r"+(?:roku|miesiąca|tygodnia|dnia|godziny|doby|etatu)\b)"
    r"|(?:jed(?:na|ną|nej)|dwie|trzy|cztery|pięć|sześć|siedem|osiem|dziewięć)" + _HWS
    + r"+(?:drug(?:a|ą|iej)|trzeci(?:a|ą|e|ch)|czwart(?:a|ą|e|ych)|piąt(?:a|ą|e|ych)|szóst(?:a|ą|e|ych)"
    r"|siódm(?:a|ą|e|ych)|ósm(?:a|ą|e|ych)|dziewiąt(?:a|ą|e|ych)|dziesiąt(?:a|ą|e|ych)))\b"
)
_SPEND_PART_FRAC = (
    r"[½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞⅐⅑⅒↉⅟]"
    r"|(?<![\d.,'’/\u2044\u2215])\d+" + _HWS + r"*[/\u2044\u2215]" + _HWS
    + r"*(?!(?:19|20)\d{2}\b)\d+(?![/\u2044\u2215]\d)"
    r"|(?<![\d.,'’])\b0[.,]\d+(?=" + _HWS + r"+(?:z|ze|kwoty|sumy|wartości|puli|środków|budżetu|limitu)\b)"
)
_SPEND_PART_PCT = (
    r"(?<![\d.,'’])\b\d+(?:[.,]\d+)?" + _HWS + r"*(?:%|(?:procent\w*|proc\.)(?![A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]))"
)
_SPEND_PARTITIVE = re.compile(
    r"(?P<word>" + _SPEND_PART_WORD + r")|(?P<frac>" + _SPEND_PART_FRAC + r")|(?P<pct>" + _SPEND_PART_PCT + r")",
    re.I,
)
_SPEND_APPOS = re.compile(r"\b(?:czyli|to" + _HWS + r"+jest)\b|\b(?:tj|tzn)\.|=", re.I)
_SPEND_PART_DOC_PRE = re.compile(
    r"\b(?:nr|numer\w*|faktur\w*|umow\w*|uchwał\w*|decyzj\w*|sygn\.?|poz\.?)" + _HWS + r"*\Z",
    re.I,
)
_SPEND_PART_MOD = r"(?:[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]+(?:ą|ę|ej|ego|ym|im)|[IVX]+\.?|\d+\.)"
_SPEND_PART_PREP_PRE = re.compile(
    r"\b(?:na|za|dla|do|w|we)" + _HWS + r"+(?:" + _SPEND_PART_MOD + _HWS + r"+){0,2}\Z",
    re.I,
)
_SPEND_FROM_PRE = re.compile(
    r"\b(?:z|ze)" + _HWS + r"+(?:(?:tej|całej|ogólnej|pozostałej|łącznej)" + _HWS + r"+)?"
    r"(?:(?:kwoty|sumy|puli|środków|wartości|limitu)" + _HWS + r"+)?\Z",
    re.I,
)
_SPEND_VAT_PRE = re.compile(
    r"(?:\bVAT\b|\bpodat\w*" + _HWS + r"+od" + _HWS + r"+towarów(?:" + _HWS + r"+i" + _HWS + r"+usług)?)"
    r"(?:" + _HWS + r"+(?:w" + _HWS + r"+wysokości|o" + _HWS + r"+stawce|stawk\w*))?"
    + _HWS + r"*(?:[:=(–—-]" + _HWS + r"*)?\Z"
)
_SPEND_VAT_POST = re.compile(
    r"\A" + _HWS + r"*(?:(?:podat\w*|stawk\w*)" + _HWS + r"+)?"
    r"(?:\bVAT\b|\bpodat\w*" + _HWS + r"+od" + _HWS + r"+towarów(?:" + _HWS + r"+i" + _HWS + r"+usług)?)"
)
_SPEND_DISC_PRE = re.compile(
    r"\b(?:rabat\w*|upust\w*|zniż(?:k\w*|ek)|marż\w*|prowizj\w*)"
    r"(?:" + _HWS + r"+(?:w" + _HWS + r"+wysokości|rzędu|do|o))?"
    + _HWS + r"*(?:[:=(–—-]" + _HWS + r"*)?\Z",
    re.I,
)
_SPEND_DISC_POST = re.compile(
    r"\A" + _HWS + r"*(?:rabat\w*|upust\w*|zniż(?:k\w*|ek)|marż\w*|prowizj\w*)\b",
    re.I,
)
_SPEND_PART_AFTER_PCT = re.compile(
    r"\A" + _HWS + r"+(?:z|ze|kwoty|sumy|wartości|puli|środków|budżetu|limitu)\b",
    re.I,
)
_COND_MARKER = re.compile(
    r"\b(?:gdyby(?:m|ś|śmy|ście)?|(?:jeśli|jeżeli)" + _HWS + r"*by(?:m|ś|śmy|ście)?)\b",
    re.I,
)
_COND_IRREALIS_CLAUSE = re.compile(
    r"\b(?:jakby(?:m|ś|śmy|ście)?|choćby(?:m|ś|śmy|ście)?|chociażby(?:m|ś|śmy|ście)?"
    r"|oby(?:m|ś|śmy|ście)?|jakoby|niechby)\b",
    re.I,
)
_COND_SUBJ_CLAUSE = re.compile(
    r"\b(?:by(?:m|ś|śmy|ście)?|żeby(?:m|ś|śmy|ście)?|aby(?:m|ś|śmy|ście)?|ażeby(?:m|ś|śmy|ście)?)\b",
    re.I,
)
_PL_INFINITIVE = re.compile(
    r"\b[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]*(?:"
    r"[aąeiyu]ć|[aąeijńuóy]ść|[aąeiyuó]źć|móc|[bp]iec|strzec|orzec|rzec|wlec|oblec|ulec|tłuc)\b",
    re.I,
)
_PL_NON_INF_NOUNS = frozenset({
    "część", "treść", "wieść", "cześć", "maść", "płeć", "sieć", "chęć", "niechęć", "pamięć", "nić",
})
_BUDGET_COND_BETWEEN = re.compile(
    r"\b(?:wynosił(?:[ao]|y)?by(?:m|ś|śmy|ście)?|był(?:[ao]|y)?by(?:m|ś|śmy|ście)?"
    r"|miał(?:[ao]|y)?by(?:m|ś|śmy|ście)?|mógłby|mogł[aoy]by"
    r"|by(?:m|ś|śmy|ście)?" + _HWS + r"+(?:wynosi\w*|był\w*|miał\w*)"
    r"|(?:wynosił\w*|był\w*|miał\w*)" + _HWS + r"+by(?:m|ś|śmy|ście)?)\b",
    re.I,
)
_COND_ENCLITIC_BY = re.compile(r"\S" + _HWS + r"+\bby(?:m|ś|śmy|ście)?\b", re.I)
_COND_CLAUSE_BREAK = re.compile(r"\A(?:a|ale|lecz|natomiast|zaś|więc|dlatego|stąd)\b", re.I)
_COND_APODOSIS = re.compile(r"\b(?:[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]+by(?:m|ś|śmy|ście)?|by(?:m|ś|śmy|ście)?)\b", re.I)
_COND_PROTASIS_VERB = re.compile(
    r"\b(?:trzeba|można|warto|nie|(?:za)?brakło|doszło|był[ao]?|były|byli|wynosił[ao]?"
    r"|przekroczył[ao]?|odmówiono|zatwierdzono|odrzucono|wydano|wykorzystano|zużyto|wydatkowano)\b",
    re.I,
)
_COND_AFTER = re.compile(_HWS + r"+by\b", re.I)
_FEE_ALT_WORD = re.compile(
    r"\b(?:dostaw\w*|wysyłk\w*|przesyłk\w*|transport\w*|kurier\w*|paczkomat\w*"
    r"|ekspres\w*|priorytet\w*|standardow\w*|ekonomiczn\w*|pobrani\w*|odbi(?:ór|oru|orem|orze))\b",
    re.I,
)
_FEE_UNREL_NOUN = re.compile(
    r"\b(?:limit\w*|kaucj\w*|faktur\w*|rachun\w*|paragon\w*|zaliczk\w*|zaliczek|przedpłat\w*|zadat(?:ek|k\w*)"
    r"|budżet\w*|rabat\w*|zniżk\w*|upust\w*|kar(?:a|y|ze|ę|ą))\b",
    re.I,
)
_FEE_PRE_PICKUP = re.compile(
    r"\b(?:osobist\w*" + _HWS + r"+)?odbi(?:ór|oru|orem)\b"
    r"(?:" + _HWS + r"+(?!(?:lub|albo|bądź|nie|niemożliw\w*|niedostępn\w*|brak)\b)[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]+){0,3}"
    + _HWS + r"*(?:\b(?:lub|albo|bądź)\b|/)",
    re.I,
)
_FEE_PRE_ADJ_LINK = re.compile(r"\A" + _HWS + r"*(?:(?:za|na)" + _HWS + r"+)?\Z", re.I)
_FEE_SLASH_ALT = re.compile(r"\A(?:" + _HWS + r"*(?:netto|brutto))?" + _HWS + r"*/", re.I)
_HAS_LETTER = re.compile(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]")
# the end of a number that the digits right after it continue: "2." or "1," (dot thousands or a decimal part),
# an apostrophe group ("2'"), or space-separated groups ("2 ", "1 000 "), which a group of exactly three digits
# continues (fraction denominators are checked via _is_fraction_denom in _continues)
NUM_TAIL = re.compile(r"(?:\d[.,'’]|(?<![\d.,'’])\d{1,3}(?:" + ZS + r"\d{3})*" + ZS + r")\Z")


# a minus right before an amount's digits, after a space, a tab, an opening bracket or quote, a colon or "=";
# a spaced Unicode mathematical minus (\u2212) is unary only after start-of-string/line, unary punctuation, or a
# value-introducing verb like "wynosi" (not after an operand word/digit/unit in binary subtraction)
_UNSPACED_MINUS_PREV = _HWS_CHARS | frozenset(",;([:=„\"{«")
_SPACED_MINUS_PREV = frozenset("\n,;([:=„\"{«")
_UNARY_MINUS_WORD = re.compile(r"\b(?:wynosi(?:ł[ao]?)?|wyniósł|wyniosła|równ(?:y|a|e|ą|ym)|równa\s+się)\Z", re.I)
_BIN_MINUS_AMT_CURR = re.compile(
    r"\d" + ZS + r"?(?:zł|PLN|euro|EUR|€)(?:" + _HWS + r"*\(" + _HWS + r"*(?:netto|brutto)" + _HWS + r"*\)|"
    + ZS + r"+(?:netto|brutto))?" + _HWS + r"+\Z",
    re.I,
)
MINUS_BEFORE = re.compile(
    r"(?:[\t,;(\[:=„\"{«]|" + ZS + r")[-\u2212\u2013]\Z"
    r"|(?:^|\n)\u2212\Z"
    r"|(?:(?:^|[\n,;(\[:=„\"{«])" + _HWS + r"*"
    r"|\b(?:wynosi(?:ł[ao]?)?|wyniósł|wyniosła|równ(?:y|a|e|ą|ym)|równa\s+się)" + _HWS + r"+)\u2212" + _HWS + r"+\Z",
    re.I,
)


def _has_minus_before(text, a):
    """Whether text[a:] is preceded by a unary minus sign (not binary subtraction like '1 000 zł − 200 zł')."""
    i = a - 1
    while i >= 0 and text[i] in _HWS_CHARS:
        i -= 1
    if i < 0 or text[i] not in ("-", "\u2212", "\u2013"):
        return False
    ch = text[i]
    if i == a - 1:
        if i == 0:
            return ch == "\u2212"
        prev = text[i - 1]
        if prev in _HWS_CHARS and _BIN_MINUS_AMT_CURR.search(text, max(0, i - 32), i):
            return False
        return prev in _UNSPACED_MINUS_PREV or (ch == "\u2212" and prev == "\n")
    if ch != "\u2212":
        return False
    j = i - 1
    while j >= 0 and text[j] in _HWS_CHARS:
        j -= 1
    if j < 0 or text[j] in _SPACED_MINUS_PREV:
        return True
    return j < i - 1 and _UNARY_MINUS_WORD.search(text, max(0, j - 20), j + 1) is not None


def _signed(text, a, v):
    """v, negative when the amount at text[a:] is written with a minus ("saldo: -500 zł", "(−500 zł)", "− 100 zł"; it
    was read as positive). Not after a digit or a letter ("100-500 zł" is a range, "FV-500" a name), nor a hyphen at a
    line's start (a list's dash), nor binary subtraction ("1 000 zł − 200 zł")."""
    if not (v and _has_minus_before(text, a)):
        return v
    return v.copy_negate() if isinstance(v, Decimal) else -v


def _continues(text, a, digits):
    """Whether the digits at text[a:] are the last group, decimal part or denominator of a longer number ("2.500 dni",
    "2 500 dni", "1,5 dnia", "1/2 dnia", "2'500 dni"): the count is not those digits alone."""
    if _is_fraction_denom(text, a):
        return True
    t = NUM_TAIL.search(text, max(0, a - 48), a)
    return t is not None and (t.group().rstrip().endswith((".", ",", "'", "’")) or len(digits) == 3)


_FRAC_PRE_OK = frozenset("([{:;=„\"«")


def _is_fraction_denom(text, pos):
    """Whether the number at text[pos:] is the denominator of a fraction (e.g. '1/2 zł', '1 / 2 euro'),
    not a table/field separator after a date, invoice code or decimal (e.g. '2026-01-15 / 100 zł',
    '12/2026 / 100 zł')."""
    i = pos - 1
    while i >= 0 and text[i] in _HWS_CHARS:
        i -= 1
    if i < 0 or text[i] not in ("/", "\u2044", "\u2215"):
        return False
    i -= 1
    while i >= 0 and text[i] in _HWS_CHARS:
        i -= 1
    if i < 0 or not text[i].isdecimal():
        return False
    while i >= 0 and text[i].isdecimal():
        i -= 1
    if i >= 0 and text[i] in ("-", "\u2212", "\u2013", "+"):
        i -= 1
    return i < 0 or text[i].isspace() or text[i] in _FRAC_PRE_OK


def _strip_parens(s):
    """Remove balanced parenthesised spans (including nested parentheses) in linear time, leaving unmatched '(' intact."""
    if "(" not in s:
        return s
    out, opens = [], []
    for ch in s:
        if ch == "(":
            opens.append(len(out))
            out.append(ch)
        elif ch == ")" and opens:
            del out[opens.pop():]
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


_PURE_PAREN_MONEY = re.compile(r"\(" + _HWS + r"*" + _SUB_TAIL_MONEY + _HWS + r"*\)\Z", re.I)


def _blank_parens(s, *, keep_money_parens=False):
    """Replace balanced parenthesised spans with equal-length spaces in O(N) time so character offsets remain 1-to-1.
    When keep_money_parens is True, top-level '(50 zł)' spans unwrap only '(' and ')' to spaces."""
    if "(" not in s:
        return s
    n = len(s)
    diff = [0] * (n + 1)
    unwrapped = []
    opens = []
    matched = False
    for i, ch in enumerate(s):
        if ch == "(":
            opens.append(i)
        elif ch == ")" and opens:
            start = opens.pop()
            if keep_money_parens and not opens and i - start <= 48 and _PURE_PAREN_MONEY.match(s, start, i + 1):
                unwrapped.append(start)
                unwrapped.append(i)
            else:
                diff[start] += 1
                diff[i + 1] -= 1
            matched = True
    if not matched:
        return s
    out = list(s)
    cur = 0
    for i in range(n):
        cur += diff[i]
        if cur > 0:
            out[i] = " "
    for idx in unwrapped:
        out[idx] = " "
    return "".join(out)


def _has_tier_minus_before(text, pos):
    """Whether a tier price at text[pos:] is preceded by an unspaced unary minus ('-5 zł', '–5 zł', ',-5 zł',
    distinct from a list bullet '- 5 zł') or a Unicode minus ('−5 zł', 'oraz − 5 zł')."""
    if pos >= 1 and text[pos - 1] in ("-", "\u2013") and (pos == 1 or text[pos - 2] in "\n,;([:=„\"{«"):
        return True
    i = pos - 1
    while i >= 0 and text[i] in _HWS_CHARS:
        i -= 1
    return i >= 0 and text[i] == "\u2212"


def _has_partitive_spend(between):
    """Whether a spending phrase specifies a fraction/part of the bound amount (e.g. 'połowę z', '3/4 z kwoty',
    'część z', '50% z') rather than naming the resolved spent amount via apposition ('1/2 kwoty, czyli 500 zł')."""
    last_end = None
    used_vat_end = 0
    for pm in _SPEND_PARTITIVE.finditer(between):
        tok = pm.group()
        kind = pm.lastgroup
        pre = between[:pm.start()]
        post = between[pm.end():]
        if (kind == "word"
                and tok.lower().startswith(("częś", "pół", "połow"))
                and _SPEND_PART_PREP_PRE.search(pre)
                and not _SPEND_PART_AFTER_PCT.match(post)):
            continue
        if kind == "frac" and any(ch in tok for ch in ("/", "\u2044", "\u2215")) and _SPEND_PART_DOC_PRE.search(pre):
            continue
        if kind == "pct" and not _SPEND_PART_AFTER_PCT.match(post):
            vm_post = _SPEND_VAT_POST.match(post)
            if vm_post:
                used_vat_end = pm.end() + vm_post.end()
                continue
            if _SPEND_VAT_PRE.search(pre, used_vat_end):
                continue
            if _SPEND_DISC_POST.match(post) or _SPEND_DISC_PRE.search(pre):
                continue
        last_end = pm.end()
    if last_end is None:
        return False
    return _SPEND_APPOS.search(between[last_end:]) is None


def _has_infinitive_coord_break(s):
    for inf_m in _PL_INFINITIVE.finditer(s):
        if inf_m.group().lower() in _PL_NON_INF_NOUNS:
            continue
        return _ADD_CONJ.search(s, inf_m.end()) is not None
    return False


def _has_cond_marker(text, lo, hi, *, pre_verb=False, allow_protasis=False):
    """Whether a counterfactual/irrealis/subjunctive marker governs the clause immediately before hi."""
    seg = _strip_parens(text[lo:hi])
    hard = max(seg.rfind(";"), seg.rfind(":"))
    if hard >= 0:
        seg = seg[hard + 1:]
    last_comma = seg.rfind(",")
    tail = seg[last_comma + 1:] if last_comma >= 0 else seg
    if _COND_MARKER.search(tail) or _COND_IRREALIS_CLAUSE.search(tail):
        return True
    if pre_verb:
        last_sm = None
        for sm in _COND_SUBJ_CLAUSE.finditer(tail):
            last_sm = sm
        if last_sm is not None and not _has_infinitive_coord_break(tail[last_sm.end():]):
            return True
    elif _COND_ENCLITIC_BY.search(tail):
        return True
    if last_comma >= 0:
        last_cm = None
        for cm in _COND_MARKER.finditer(seg):
            last_cm = cm
        if last_cm is None:
            for cm in _COND_IRREALIS_CLAUSE.finditer(seg):
                last_cm = cm
                allow_protasis = False
        if last_cm is not None:
            after_cond = seg[last_cm.end():]
            if allow_protasis:
                clauses = after_cond.split(",")[1:]
                if clauses and not any(_COND_CLAUSE_BREAK.match(c.strip()) for c in clauses):
                    return True
            c1, c2 = after_cond.find(","), after_cond.rfind(",")
            if 0 <= c1 < c2 and c2 - c1 - 1 <= 80:
                before_p = after_cond[:c1].strip()
                paren = after_cond[c1 + 1:c2]
                after_p = after_cond[c2 + 1:].strip()
                if not _COND_CLAUSE_BREAK.match(after_p):
                    if not before_p:
                        return True
                    if (_COND_MARKER.match(last_cm.group())
                            and len(before_p) <= 40 and len(before_p.split()) <= 4
                            and not _COND_PROTASIS_VERB.search(before_p)
                            and not _COND_APODOSIS.search(paren)):
                        return True
        if pre_verb:
            last_by = None
            for bm in _COND_ENCLITIC_BY.finditer(seg):
                last_by = bm
            for bm in _COND_SUBJ_CLAUSE.finditer(seg):
                if bm.group().lower().startswith(("żeby", "aby", "ażeby")):
                    if last_by is None or bm.start() > last_by.start():
                        last_by = bm
            if last_by is not None:
                after_by = seg[last_by.end():]
                c1, c2 = after_by.find(","), after_by.rfind(",")
                if 0 <= c1 < c2 and c2 - c1 - 1 <= 80 and not after_by[:c1].strip():
                    if not _COND_CLAUSE_BREAK.match(after_by[c2 + 1:].strip()):
                        return True
    return False


def _easter(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mo = (h + l - 7 * m + 114) // 31
    return date(y, mo, (h + l - 7 * m + 114) % 31 + 1)


def holidays(y):
    """Statutory days off in Poland (ustawa z 18 stycznia 1951 r.; 22 July 1945-1989, 3 May from 1990, 15 August
    outside 1961-1988, 11 November from 1989, 6 January up to 1960 and from 2011, 12 November 2018 once by the act of
    9 November 2018, 24 December from 2025)."""
    e = _easter(y)
    h = {date(y, 1, 1): "Nowy Rok", e: "Wielkanoc",
         e + timedelta(days=1): "Poniedziałek Wielkanocny", date(y, 5, 1): "Święto Pracy",
         e + timedelta(days=49): "Zielone Świątki", e + timedelta(days=60): "Boże Ciało",
         date(y, 11, 1): "Wszystkich Świętych",
         date(y, 12, 25): "Boże Narodzenie", date(y, 12, 26): "drugi dzień Bożego Narodzenia"}
    if 1945 <= y <= 1989:
        h[date(y, 7, 22)] = "Narodowe Święto Odrodzenia Polski"
    if y >= 1990:
        h[date(y, 5, 3)] = "Święto Konstytucji 3 Maja"
    if not (1961 <= y <= 1988):
        h[date(y, 8, 15)] = "Wniebowzięcie NMP"
    if y >= 1989:
        h[date(y, 11, 11)] = "Święto Niepodległości"
    if y <= 1960 or y >= 2011:
        h[date(y, 1, 6)] = "Trzech Króli"
    if y == 2018:
        h[date(2018, 11, 12)] = "setna rocznica odzyskania niepodległości"
    if y >= 2025:
        h[date(y, 12, 24)] = "Wigilia Bożego Narodzenia"
    return h


def fmt(d):
    return f"{d.day} {MONTHS[d.month - 1]} {d.year} r."


def add_months(d, k):
    y, m = divmod(d.year * 12 + d.month - 1 + k, 12)
    m += 1
    last = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)).day
    return date(y, m, min(d.day, last))


def _dates(text):
    """Dates in order of first appearance, deduplicated."""
    found = []
    for rx, conv in ((DATE_TXT, lambda g: (int(g[2]), MONTHS.index(g[1]) + 1, int(g[0]))),
                     (DATE_NUM, lambda g: (int(g[2]), int(g[1]), int(g[0]))),
                     (DATE_ISO, lambda g: (int(g[0]), int(g[1]), int(g[2])))):
        for m in rx.finditer(text):
            try:
                found.append((m.start(), date(*conv(m.groups()))))
            except ValueError:
                pass
    return list(dict.fromkeys(d for _, d in sorted(found)))


def _date_at(text, pos):
    """A date starting right at text[pos:], or None."""
    for rx, conv in ((DATE_TXT, lambda g: (int(g[2]), MONTHS.index(g[1]) + 1, int(g[0]))),
                     (DATE_NUM, lambda g: (int(g[2]), int(g[1]), int(g[0]))),
                     (DATE_ISO, lambda g: (int(g[0]), int(g[1]), int(g[2])))):
        m = rx.match(text, pos)
        if m:
            try:
                return date(*conv(m.groups()))
            except ValueError:
                return None
    return None


def _durations(text):
    out = {}  # (n, unit) in order of first appearance
    for m in DURATION.finditer(text):
        if _continues(text, m.start(1), m.group(1)):  # (2.500 dni was read as 500 dni)
            continue
        n, u = int(m.group(1)), m.group(2)
        if u in ("dnia", "dzień", "tydzień", "miesiąc", "rok") and n != 1:
            continue
        unit = "d" if u.startswith("d") else "w" if u.startswith("ty") else "m" if u.startswith("mie") else "y"
        if not TEMU_AFTER.match(text, m.end()):
            out.setdefault((n, unit))
    for m in DUR_WORD.finditer(text):  # "w terminie tygodnia", "miesiąca", "roku" = 1 unit
        before = text[max(0, m.start() - 32):m.start()]
        after_hi = min(len(text), m.end() + 32)
        word = m.group(1)
        if (YEAR_BEFORE.search(before) or DUR_ORD_BEFORE.search(before)
                or FRACTION_BEFORE.search(before) or TEMU_AFTER.match(text, m.end())
                or (word in ("miesiąc", "miesiąca") and DUR_MONTH_AFTER.match(text, m.end(), after_hi))
                or (word in ("rok", "roku") and DUR_YEAR_AFTER.match(text, m.end(), after_hi)
                    and not (word == "rok" and _DUR_NA_BEFORE.search(before)))
                or not DUR_CTX_BEFORE.search(before)):
            continue
        out.setdefault((1, {"ty": "w", "mi": "m", "ro": "y"}[word[:2]]))
    return list(out)[:MAX_DURATIONS]


def _plus(d, n, unit):
    """d + n units, or None when the result is outside date.min..date.max (year 1..9999)."""
    try:
        if unit == "d":
            return d + timedelta(days=n)
        if unit == "w":
            return d + timedelta(weeks=n)
        if unit == "m":
            return add_months(d, n)
        try:
            return d.replace(year=d.year + n)
        except ValueError:
            return d.replace(year=d.year + n, day=28)
    except (OverflowError, ValueError):
        return None


UNIT_PL = {"d": ("dzień", "dni"), "w": ("tydzień", "tygodnie"), "m": ("miesiąc", "miesiące"), "y": ("rok", "lata")}


def _pl_amount(x):
    with localcontext() as c:  # long amounts (> 26 digits) would exceed the default precision of quantize
        c.prec = 60
        q = x.quantize(Decimal("0.01"), ROUND_HALF_UP)
    s = f"{q:,.2f}".replace(",", " ").replace(".", ",")
    return f"{s} zł"


def _dec(raw):
    return Decimal(re.sub(ZS, "", raw).replace(".", "").replace(",", "."))


def _q(x):
    with localcontext() as c:
        c.prec = 60
        return x.quantize(Decimal("0.01"), ROUND_HALF_UP)


def _pl_num(x):
    """A number in Polish notation without a unit: 2 000 000, 139 000,50."""
    s = f"{x:,.0f}" if x == x.to_integral_value() else f"{_q(x):,.2f}"
    return s.replace(",", " ").replace(".", ",")


def _cut(text, a, n):
    """Window of n characters from a, up to the end of the sentence."""
    w = text[a:a + n]
    b = BOUND.search(w)
    return w[:b.start()] if b else w


def _is_rate_between(between):
    """Whether the text between "kurs" and a zł amount contains only exchange-rate wording (and optional dates)."""
    if ";" in between:
        return False
    s = DATE_ISO.sub(" ", DATE_NUM.sub(" ", DATE_TXT.sub(" ", between)))
    return all(w in RATE_WORDS for w in re.findall(r"\w+", s.lower()))


def _is_other_rate(clause_after):
    """Whether the clause immediately following a rate value denotes a non-EUR currency or a non-unit denominator
    (e.g. 'za 1 USD', '/CHF', 'za 100 EUR', '(USD/PLN)', 'dla dolara')."""
    dm = RATE_DENOM.match(clause_after)
    if dm and not RATE_ONE_EUR.match(clause_after, dm.end()):
        return True
    return NON_EUR_CURR.search(clause_after) is not None


def _in_spans(spans, pos):
    i = bisect_right(spans, (pos, float("inf"))) - 1
    return i >= 0 and pos < spans[i][1]


def _scan_rates(text):
    """Exchange rates the text states -> (eur_rates, explicit, all_rates) where each rate is (position, "4,3770")
    with 1 < rate < 10. `all_rates` collects every candidate rate in each FX `kurs` window before filtering non-EUR or
    non-unit rates, so multi-rate ambiguity fires without scanning overlapping windows quadratically."""
    rates, all_rates = [], []
    has_non_eur = NON_EUR_CURR.search(text) is not None
    kurs_ms = list(KURS.finditer(text))
    for idx, m in enumerate(kurs_ms):
        hi = min(len(text), m.end() + 160)
        if idx + 1 < len(kurs_ms):
            hi = min(hi, kurs_ms[idx + 1].start())
        w = _cut(text, m.end(), hi - m.end())
        rs = [r for r in RATE_ANY.finditer(w) if not _is_fraction_denom(text, m.end() + r.start(1))]
        if not rs or not _is_rate_between(w[:rs[0].start(1)]):
            continue
        for r in rs:
            all_rates.append((m.end() + r.start(1), r.group(1)))
        r0 = rs[0]
        clause_after = re.split(r"[,;]", w[r0.end():], maxsplit=1)[0]
        if not _is_other_rate(clause_after) and (
            not has_non_eur
            or EUR_NAMED.search(w[:r0.start(1)]) is not None
            or EUR_NAMED.search(clause_after) is not None
        ):
            rates.append((m.end() + r0.start(1), r0.group(1)))
    for rx, grp in ((RATE_PER, 1), (RATE_EQ, 0)):
        found = [(m.start(1), m.group(1)) for m in rx.finditer(text) if not _is_fraction_denom(text, m.start(grp))]
        rates += found
        all_rates += found
    explicit = {m.start(1): (m.start(2), m.group(2)) for m in EURO_X_RATE.finditer(text)
                if not _is_fraction_denom(text, m.start(1))}
    ext_vals = list(explicit.values())
    rates += ext_vals
    all_rates += ext_vals
    rates = [(p, r) for p, r in rates if 1 < _dec(r) < 10]
    all_rates = [(p, r) for p, r in all_rates if 1 < _dec(r) < 10]
    kept = set(rates)
    return rates, {k: v for k, v in explicit.items() if v in kept}, all_rates


def _rates(text):
    """Exchange rates the text states, as [(position, "4,3770")] (1 < rate < 10): "kurs … 4,3770 zł", "4,2586 zł za
    1 euro", "1 EUR = 4,31 zł", "216 000 euro × 4,31 zł"; and the explicit euro × rate pairs {euro position: rate}."""
    rates, explicit, _ = _scan_rates(text)
    return rates, explicit


_BEZ_VAT = re.compile(r"\bbez(?:[\t \u00a0\u202f]+podatku)?[\t \u00a0\u202f]+\Z", re.I)


def _preceded_by_bez(text, pos):
    return _BEZ_VAT.search(text[max(0, pos - 24):pos]) is not None


def _is_vat_after(between, text, m_end, sent_end):
    if len(between) > 50 or ";" in between or VAT_AFTER_PREP.search(between):
        return False
    s = _VAT_RATE_IN_BETWEEN.sub(" ", between)
    if "," in s:
        return False
    if not all(w in VAT_AFTER_WORDS for w in re.findall(r"\w+", s.lower())):
        return False
    joined = VAT_AFTER_JOIN.search(between) is not None
    if joined or _VAT_RATE_IN_BETWEEN.search(between):
        hi = min(sent_end, m_end + 48)
        if (joined and VAT_JOIN_OK.match(text, m_end, hi) is None) or VAT_NON_VAT_AFTER.match(text, m_end, hi) is not None:
            return False
        if _VAT_JOIN_PRED.match(text, m_end, hi) is not None:
            clause_tail = re.split(r"[,;.\n%)]", text[m_end:hi], maxsplit=1)[0]
            if _VAT_PER_YEAR.search(clause_tail):
                return False
            m_nv = VAT_BEFORE_NON_VAT.search(clause_tail)
            if m_nv and not _VAT_TAIL_NON_VAT_PREP.search(clause_tail[:m_nv.start()]):
                return False
    return True


def _is_vat_before(between, pre_seg="", post_ctx=""):
    if len(between) > 30 or ";" in between:
        return False
    tail = between[between.rfind("%") + 1:] if "%" in between else between
    if any(w in VAT_BEFORE_CONJ for w in re.findall(r"\w+", tail.lower())):
        return False
    s = _VAT_RATE_IN_BEFORE.sub(" ", between)
    if "," in s or ("(" in s and s.strip() != "("):
        return False
    if not all(w in VAT_BEFORE_WORDS for w in re.findall(r"\w+", s.lower())):
        return False
    if pre_seg:
        m_nv = VAT_BEFORE_NON_VAT.search(pre_seg)
        if m_nv and not VAT_ATTACH_LINK.search(pre_seg[m_nv.end():]):
            return False
        if VAT_RATE_NEG_BEFORE.search(pre_seg):
            return False
    if post_ctx and VAT_RATE_NEG_AFTER.match(post_ctx):
        return False
    return True


def _vat_rates(text):
    """The VAT rates a text states: 23, 8 or 5% (not a decimal like 13,5%) directly associated with "VAT" or
    "podatek od towarów (i usług)" in the same sentence, excluding discount percentages (rabat, zniżka, upust) and
    suppressing calculation when an unsupported VAT rate (e.g. 0% or 7,5%) is stated."""
    ctx = [(m.start(), m.end()) for m in VAT_CTX.finditer(text) if not _preceded_by_bez(text, m.start())]
    if not ctx:
        return set()
    bounds = [m.start() for m in BOUND.finditer(text)]
    found = set()
    prev_end = 0
    for m in VAT_PCT.finditer(text):
        raw_rate = m.group(1)
        if _is_fraction_denom(text, m.start(1)):
            rate = -1
        elif "," in raw_rate or "." in raw_rate:
            if int(re.split(r"[.,]", raw_rate, maxsplit=1)[0]) > 30:
                prev_end = m.end()
                continue
            rate = -1
        else:
            rate = int(raw_rate)
            if rate > 30:
                prev_end = m.end()
                continue
        i = bisect_left(bounds, m.start())
        a = bounds[i - 1] + 1 if i else 0
        b = bounds[i] if i < len(bounds) else len(text)
        j = bisect_left(ctx, (m.start(),))
        prev_ctx = ctx[j - 1] if j > 0 and ctx[j - 1][0] >= a else None
        next_ctx = ctx[j] if j < len(ctx) and ctx[j][1] <= b else None
        prev_ok = prev_ctx is not None and m.start() - prev_ctx[1] <= 50
        next_ok = next_ctx is not None and next_ctx[0] - m.end() <= 30
        if not prev_ok and not next_ok:
            prev_end = m.end()
            continue
        # exclude percentages labelled as discounts or negated in their own local clause
        pre_lo = max(a, m.start() - 32, prev_end, prev_ctx[1] if prev_ctx else 0)
        pre_seg = text[pre_lo:m.start()]
        same_clause_prev = prev_end > a and (prev_ctx is None or prev_ctx[1] <= prev_end)
        for sep in (",", ";", "(", "+"):
            p = pre_seg.rfind(sep)
            if p >= 0:
                pre_seg = pre_seg[p + 1:]
                same_clause_prev = False
        if same_clause_prev and next_ok and "(" not in text[m.end():next_ctx[0]]:
            last_cm = None
            for cm in _VAT_CONJ_SEP.finditer(pre_seg):
                last_cm = cm
            if last_cm:
                tail_after_conj = pre_seg[last_cm.end():]
                if all(w in VAT_BEFORE_WORDS for w in re.findall(r"\w+", tail_after_conj.lower())):
                    pre_seg = tail_after_conj
        post_hi = min(b, m.end() + 20, next_ctx[0] if next_ctx else b)
        post_seg = text[m.end():post_hi]
        for sep in (",", ";", ")", ".", "%"):
            p = post_seg.find(sep)
            if p >= 0:
                post_seg = post_seg[:p]
        cm = _VAT_CONJ_SEP.search(post_seg)
        if cm:
            post_seg = post_seg[:cm.start()]
        if (DISCOUNT_NEAR.search(pre_seg) or DISCOUNT_NEAR.search(post_seg)
                or VAT_RATE_NEG_BEFORE.search(pre_seg)
                or VAT_RATE_NEG_AFTER.match(text[m.end():min(b, m.end() + 40)])):
            prev_end = m.end()
            continue
        post_ctx = text[next_ctx[1]:min(b, next_ctx[1] + 40)] if next_ok else ""
        if ((prev_ok and _is_vat_after(text[prev_ctx[1]:m.start()], text, m.end(), b))
                or (next_ok and _is_vat_before(text[m.end():next_ctx[0]], pre_seg, post_ctx))):
            found.add(rate)
        prev_end = m.end()
    if not found or not (found <= VAT_SUPPORTED):
        return set()
    return found


def _money(text, covered, vat_rates=None, scanned_rates=None):
    """Money arithmetic of a state: (computation lines, comparison lines). `covered`: amounts whose net/gross the VAT
    line of facts() already gives."""
    bounds = [m.start() for m in BOUND.finditer(text)]

    def sent(pos):
        return bisect_left(bounds, pos)

    # stated zł amounts; use: None (free), "rate", "alias" (a stated equivalent of a conversion), "op" (an operand:
    # unit price, fee, budget, spending), "subj" (a labelled amount or a lone line price, compared via the pool)
    st, frac_starts, frac_ends = [], [], []
    for m in STATED.finditer(text):
        if _is_fraction_denom(text, m.start(1)):
            frac_starts.append(m.start())
            frac_ends.append(m.end())
            continue
        st.append(dict(s=m.start(), e=m.end(), v=_signed(text, m.start(1), _dec(m.group(1))), use=None,
                       lab=(LABEL.match(text, m.end()) or [None, None])[1]))
    at = {a["s"]: a for a in st}  # (in text order: lookups by position, not scans of every amount per lookup)
    starts = [a["s"] for a in st]

    def has_frac(lo, hi):
        return bisect_left(frac_starts, lo) < bisect_left(frac_starts, hi)

    def stated_at(pos):
        return at.get(pos)

    def first_free(a, n):
        lim = a + len(_cut(text, a, n))
        for i in range(bisect_left(starts, a), bisect_left(starts, lim)):
            if st[i]["use"] is None:
                return st[i]
        return None

    calc, refs, subjects = [], [], []

    # 1. euro × the stated exchange rate
    rates, explicit, all_rates = _scan_rates(text) if scanned_rates is None else scanned_rates
    for p, _ in all_rates:
        a = stated_at(p)
        if a:
            a["use"] = "rate"
    distinct = {}
    for _, r in rates:
        distinct.setdefault(_dec(r), r)
    distinct_all = {_dec(r) for _, r in all_rates}
    rate_per_spans = [(m.start(), m.end()) for m in RATE_PER.finditer(text) if not _is_fraction_denom(text, m.start(1))]
    eur, seen = [], set()
    for m in EURO.finditer(text):
        if _in_spans(rate_per_spans, m.start()) or EQ_NEXT.match(text, m.end()) or _is_fraction_denom(text, m.start(1)):
            continue  # the "za 1 euro" / "/1 euro" / "1 EUR =" of a rate, or a fraction denominator ("1/2 euro")
        v = _signed(text, m.start(1), _dec(m.group(1)))
        if v == 1 and RATE_EUR_PRE.search(text, max(0, m.start() - 8), m.start()):
            continue
        if v not in seen:
            seen.add(v)
            eur.append((m.start(), v))
    for p, v in eur[:MAX_EURO]:
        if p in explicit:
            r = explicit[p][1]
        elif len(distinct_all) == 1 and len(distinct) == 1:
            r = next(iter(distinct.values()))
        else:
            near_all = {_dec(r) for pos, r in all_rates if sent(pos) == sent(p)}
            near = {_dec(r): r for pos, r in rates if sent(pos) == sent(p)}
            if len(near_all) != 1 or len(near) != 1:
                continue
            r = next(iter(near.values()))
        c = _q(v * _dec(r))
        calc.append(f"{_pl_num(v)} euro × {r} zł = {_pl_amount(c)}")
        for a in st:
            if a["use"] is None and a["v"] == c and sent(a["s"]) == sent(p):
                a["use"] = "alias"
        refs.append(c)

    # 2. budget minus spending (when > 1 budget declaration exists, each takes spendings only from its own sentence)
    all_spends = list(USED.finditer(text))
    spend_starts = [u.start() for u in all_spends]
    decls, scaled_budgets = [], []  # scaled_budgets: [(sent_idx, m_start, scale_end)]
    for m in BUDGET.finditer(text):
        b = first_free(m.end(), 80)
        if b:
            sm = BUDGET_SCALE.search(text, m.end(), b["s"])
            if sm:
                j = bisect_left(spend_starts, m.end())
                if not (j < len(spend_starts) and spend_starts[j] < sm.start()):
                    scaled_budgets.append((sent(m.start()), m.start(), sm.end()))
                continue
        else:
            sm = BUDGET_SCALE_AMT.search(_cut(text, m.end(), 80))
            if sm:
                j = bisect_left(spend_starts, m.end())
                if not (j < len(spend_starts) and spend_starts[j] < m.end() + sm.start()):
                    scaled_budgets.append((sent(m.start()), m.start(), m.end() + sm.end()))
            continue
        if decls and decls[-1][1] is b:
            continue
        j = bisect_left(spend_starts, m.end())
        if j < len(spend_starts) and spend_starts[j] < b["s"]:
            continue  # reference like "z budżetu wydano ..." rather than a budget declaration
        decls.append((m, b))
    multi_budget = len(decls) + len(scaled_budgets) > 1
    decl_sents = {sent(b["s"]) for _, b in decls}
    if multi_budget and any(sent(u.start()) not in decl_sents for u in all_spends):
        decls = []
    scaled_starts = [p for _, p, _ in scaled_budgets]
    scaled_first_end = {}
    for s_idx, _, s_end in scaled_budgets:
        scaled_first_end.setdefault(s_idx, s_end)
    for idx, (m, b) in enumerate(decls):
        if b["use"] is not None:
            continue
        scope_lo = 0 if idx == 0 and not (scaled_starts and scaled_starts[0] < m.start()) else m.start()
        scope_hi = decls[idx + 1][0].start() if idx + 1 < len(decls) else len(text)
        ns = bisect_right(scaled_starts, m.start())
        if ns < len(scaled_starts) and scaled_starts[ns] < scope_hi:
            scope_hi = scaled_starts[ns]
        if b["s"] >= scope_hi:
            continue
        used, taken = [], set()
        spends = all_spends[bisect_left(spend_starts, scope_lo):bisect_left(spend_starts, scope_hi)]
        sb = sent(b["s"])
        win = (sb,) if multi_budget else (sb, sb + 1)
        in_win = [u for u in spends if sent(u.start()) in win]
        sb_start = bounds[sb - 1] + 1 if sb > 0 else 0
        sb_end = min(bounds[sb] if sb < len(bounds) else len(text), scope_hi)
        first_u_in_sb = next((u.start() for u in in_win if sent(u.start()) == sb and u.start() >= m.end()), sb_end)
        b_clause_free = sum(1 for i in range(bisect_left(starts, m.end()), bisect_left(starts, first_u_in_sb))
                            if st[i]["use"] is None)
        is_delta = (BUDGET_DELTA.search(text, m.end(), b["s"]) is not None
                    or (BUDGET_CHANGE.search(text, m.end(), b["s"]) is not None
                        and BUDGET_TO.search(text, m.end(), b["s"]) is None))
        prev_in_sb = idx > 0 and sent(decls[idx - 1][1]["s"]) == sb
        prev_has_spend = (prev_in_sb
                          and bisect_left(spend_starts, m.start()) > bisect_left(spend_starts, decls[idx - 1][1]["s"]))
        scaled_before_in_sb = sb in scaled_first_end and scaled_first_end[sb] <= m.start()
        is_sub_budget = scaled_before_in_sb or (prev_in_sb and (
            not prev_has_spend or W_TYM.search(text, decls[idx - 1][1]["s"], m.start()) is not None
        ))
        # No remainder when the budget clause holds more than one amount, is non-positive/approximate/negated or a
        # delta, is hypothetical or a sub-budget, a spending verb falls outside its window, is negated/hypothetical/
        # partitive/bounded before or after, is nested via "w tym", holds more than one amount, or fails to bind a
        # distinct unconsumed non-negative amount in its own clause.
        bad = (b["v"] <= 0 or "\u2212" in text[m.end():b["s"]]
               or _has_cond_marker(text, max(sb_start, m.start() - 160), m.start(), allow_protasis=True)
               or _BUDGET_COND_BETWEEN.search(text, m.end(), b["s"]) is not None
               or b_clause_free != 1 or is_delta or is_sub_budget
               or BUDGET_SCALE_AMT.search(text, b["e"], first_u_in_sb) is not None
               or _NON_PLN_AMT.search(text, m.end(), first_u_in_sb) is not None
               or has_frac(m.end(), first_u_in_sb)
               or SPEND_NON_TOTAL_PRE.search(text, m.end(), b["s"]) is not None
               or SPEND_RANGE_AFTER.match(text, b["e"], min(first_u_in_sb, b["e"] + 24)) is not None
               or POST_NEG.search(text, m.end(), b["s"]) is not None
               or any(sent(u.start()) not in win for u in spends))
        if not bad:
            for k_u, u in enumerate(in_win):
                if k_u > 0 and NESTED_SPEND.search(text, in_win[k_u - 1].end(), u.start()):
                    bad = True
                    break
                su = sent(u.start())
                u_sent_start = bounds[su - 1] + 1 if su > 0 else 0
                pre_start = max(u_sent_start, u.start() - 30)
                if NEG_BEFORE.search(text[pre_start:u.start()]):
                    bad = True
                    break
                u_sent_end = min(bounds[su] if su < len(bounds) else len(text), scope_hi)
                next_u_start = (in_win[k_u + 1].start()
                                if k_u + 1 < len(in_win) and sent(in_win[k_u + 1].start()) == su else u_sent_end)
                u_clause_start = max(
                    u_sent_start,
                    b["e"] if sb == su and b["e"] <= u.start() else 0,
                    in_win[k_u - 1].end() if k_u > 0 and sent(in_win[k_u - 1].start()) == su else 0,
                )
                if sb == su and m.start() >= u.end():
                    u_clause_end = min(next_u_start, m.start())
                elif sb == su and b["s"] >= u.end():
                    u_clause_end = min(next_u_start, b["s"])
                else:
                    u_clause_end = next_u_start
                if (_has_cond_marker(text, u_clause_start, u.start(), pre_verb=True)
                        or _COND_AFTER.match(text, u.end(), min(u_clause_end, u.end() + 16)) is not None
                        or BUDGET_SCALE_AMT.search(text, u.end(), u_clause_end) is not None
                        or _NON_PLN_AMT.search(text, u_clause_start, u_clause_end) is not None
                        or has_frac(u_clause_start, u_clause_end)
                        or _SPEND_RECUR_CLAUSE.search(text, u_clause_start, u_clause_end) is not None):
                    bad = True
                    break
                u_free = sum(1 for i in range(bisect_left(starts, u.end()), bisect_left(starts, u_clause_end))
                             if st[i]["use"] is None and st[i] is not b)
                if u_free > 1:
                    bad = True
                    break
                x = first_free(u.end(), max(0, min(40, u_clause_end - u.end())))
                if (not (x and x is not b and x["s"] not in taken)
                        or x["v"] < 0 or "\u2212" in text[u.end():x["s"]]
                        or POST_NEG.search(text, u.end(), x["s"])
                        or BUDGET_DELTA.search(text, u.end(), x["s"])
                        or NESTED_SPEND.search(text, u.end(), x["s"])
                        or SPEND_NON_TOTAL_PRE.search(text, u.end(), x["s"])
                        or _has_partitive_spend(text[u.end():x["s"]])
                        or (_SPEND_FROM_PRE.search(_strip_parens(text[u.end():x["s"]])) is not None
                            and _has_partitive_spend(_strip_parens(text[x["e"]:u_clause_end])[:32]))
                        or SPEND_RANGE_AFTER.match(text, x["e"], min(u_clause_end, x["e"] + 24))
                        or _SPEND_REL_AFTER.match(text, x["e"], min(u_clause_end, x["e"] + 48))
                        or _SPEND_PER_UNIT_AFTER.match(text, x["e"], min(u_clause_end, x["e"] + 80))):
                    bad = True
                    break
                used.append((u.group(1).lower(), x))
                taken.add(x["s"])
        if used and not bad:
            r = b["v"] - sum(x["v"] for _, x in used)
            calc.append(f"budżet {_pl_amount(b['v'])} − " + " − ".join(f"{w} {_pl_amount(x['v'])}" for w, x in used)
                        + f" = {_pl_amount(r)}")
            for x in [b] + [x for _, x in used]:
                x["use"] = "op"
            refs.append(_q(r))

    # 3. quantity × unit price, and the total of the lines of one list (one sentence)
    lists, bad_lists = {}, set()
    for m in PRODUCT.finditer(text):
        a = stated_at(m.end())
        if a and a["use"] is None and int(m.group(1)) > 0:
            s_idx = sent(m.start())
            s_lo = bounds[s_idx - 1] + 1 if s_idx > 0 else 0
            s_hi = bounds[s_idx] if s_idx < len(bounds) else len(text)
            if (_has_minus_before(text, m.start(1)) or _continues(text, m.start(1), m.group(1))
                    or _CHAIN_MUL_BEFORE.search(text, max(s_lo, m.start(1) - 40), m.start(1)) is not None
                    or SPEND_RANGE_AFTER.match(text, a["e"], min(s_hi, a["e"] + 24)) is not None):
                bad_lists.add(s_idx)
            lists.setdefault(s_idx, []).append((int(m.group(1)), a, m.start(1), text.rfind("×", m.start(), m.end())))
    for s_idx in bad_lists:
        for _, a, _, _ in lists.pop(s_idx, ()):
            a["use"] = "op"
    all_matched_ops = {op_pos for items in lists.values() for _, _, _, op_pos in items}
    incomplete_sents = set()
    if _MUL_OP.search(text) is not None:
        euro_x_spans = [(m.start(), m.end()) for m in EURO_X_RATE.finditer(text)]
        md_stars = set()
        if "*" in text:
            for em in _MD_EMPHASIS.finditer(text):
                md_stars.add(em.start())
                md_stars.add(em.end() - 1)
        for op in _MUL_OP.finditer(text):
            op_pos = op.start()
            if op_pos in all_matched_ops or op_pos in md_stars or _in_spans(euro_x_spans, op_pos):
                continue
            s_idx = sent(op_pos)
            s_lo = bounds[s_idx - 1] + 1 if s_idx > 0 else 0
            s_hi = bounds[s_idx] if s_idx < len(bounds) else len(text)
            pre_lo = max(s_lo, op_pos - 64)
            if (_MUL_PRICE_AFTER.match(text, op.end(), min(s_hi, op.end() + 48)) is not None
                    and _MUL_QTY_BEFORE.search(text, pre_lo, op_pos) is not None):
                incomplete_sents.add(s_idx)
                p = op.end()
                while p < s_hi and (text[p] in _HWS_CHARS or text[p] in "(-+\u2212\u2013"):
                    p += 1
                pa = stated_at(p)
                if pa and pa["use"] is None:
                    pa["use"] = "op"
            elif (_MUL_QTY_AFTER.match(text, op.end(), min(s_hi, op.end() + 24)) is not None
                    and (pm := _MUL_PRICE_BEFORE.search(text, pre_lo, op_pos)) is not None):
                incomplete_sents.add(s_idx)
                idx_p = bisect_right(starts, op_pos) - 1
                if idx_p >= 0:
                    pa = st[idx_p]
                    if pa["e"] > pm.start() and pa["s"] < op_pos and pa["use"] is None:
                        pa["use"] = "op"
    for s_idx, items in list(lists.items())[:2]:
        s_lo = bounds[s_idx - 1] + 1 if s_idx > 0 else 0
        s_hi = bounds[s_idx] if s_idx < len(bounds) else len(text)
        incomplete = s_idx in incomplete_sents
        last_end = items[-1][1]["e"]
        raw_tail = text[last_end:s_hi]
        semi = raw_tail.find(";")
        if semi >= 0:
            raw_tail = raw_tail[:semi]
        sub_tail_m = _SUB_TAIL_AMT.search(_blank_parens(raw_tail, keep_money_parens=True))
        if sub_tail_m is not None:
            sa = stated_at(last_end + sub_tail_m.start("amt"))
            if sa and sa["use"] is None:
                sa["use"] = "op"
        has_sub_tail = sub_tail_m is not None
        explicit_labs = {a["lab"] for _, a, _, _ in items if a["lab"]}
        mixed = len(explicit_labs) > 1
        labs = {a["lab"] for _, a, _, _ in items}
        lab = labs.pop() if len(labs) == 1 else None
        if len(items) == 1 and items[0][0] == 1:  # "1 szt. × P": the price is the total
            if incomplete or has_sub_tail:
                items[0][1]["use"] = "op"
            else:
                items[0][1]["use"] = "subj"
                subjects.append((items[0][1]["v"], lab, items[0][1]))
            continue
        alt = has_sub_tail
        if not alt and len(items) > 1:
            lead = _strip_parens(text[s_lo:items[0][2]])
            has_lead_label = _ALT_LABEL.search(lead) is not None
            alt = _ALT_INTRO.search(text, s_lo, items[0][2]) is not None
            if not alt:
                for i in range(len(items) - 1):
                    gap_start = items[i][1]["e"]
                    raw_gap = text[gap_start:items[i + 1][2]]
                    clean = _strip_parens(raw_gap)
                    if (_ALT_CONJ.search(clean) or _ALT_SLASH.fullmatch(clean)
                            or _SUB_OP.match(clean.strip()) or _SUB_DISCOUNT_TAIL.search(clean)
                            or _SUB_WORD.search(clean)):
                        alt = True
                        break
                    gm = _SUB_TAIL_AMT.search(_blank_parens(raw_gap, keep_money_parens=True))
                    if gm is not None:
                        sa = stated_at(gap_start + gm.start("amt"))
                        if sa and sa["use"] is None:
                            sa["use"] = "op"
                        alt = True
                        break
                    if has_lead_label:
                        lm = _ALT_LABEL.search(clean)
                        if lm and not _ADD_CONJ.search(clean[:lm.start()]):
                            alt = True
                            break
        tots = []
        for idx, (n, a, _, _) in enumerate(items):
            if n > 1 and idx < 5:
                calc.append(f"{n} × {_pl_amount(a['v'])} = {_pl_amount(n * a['v'])}")
            tots.append(n * a["v"])
            a["use"] = "op"
        if not mixed and not alt and not incomplete:
            if len(tots) > 1:
                calc.append(" + ".join(_pl_amount(t) for t in tots) + f" = {_pl_amount(sum(tots))}")
            subjects.append((sum(tots), lab, None))

    # 4. a quantity-tiered price list and the ordered quantity
    tiers = [m for m in TIER.finditer(text) if not _is_fraction_denom(text, m.start(1))]
    if len(tiers) >= 2:
        spans = [(m.start(), m.end()) for m in tiers]
        qs = {int(m.group(1)) for m in QTY.finditer(text)
              if not _in_spans(spans, m.start()) and not TIMES_NEXT.match(text, m.end())
              and not text.endswith(QTY_PRE, 0, m.start())
              and not QTY_PRE_RX.search(text, max(0, m.start() - 16), m.start())
              and not _continues(text, m.start(1), m.group(1))
              and not _has_minus_before(text, m.start(1))}
        if len(qs) == 1:
            q, hits, bad_tier = qs.pop(), [], False
            for m in tiers:
                kind, x, y = m.group(2), int(m.group(3)), m.group(4) or m.group(5)
                if kind == "poniżej":
                    ok, cond = q < x, f"{q} < {x}"
                elif kind == "do":
                    ok, cond = q <= x, f"{q} ≤ {x}"
                elif kind == "powyżej":
                    ok, cond = q > x, f"{q} > {x}"
                elif y:
                    ok, cond = x <= q <= int(y), f"{x} ≤ {q} ≤ {y}"
                else:
                    ok, cond = q >= x, f"{q} ≥ {x}"
                if ok:
                    a = stated_at(m.start(1))
                    if a is None or a["v"] < 0 or _has_tier_minus_before(text, m.start(1)):
                        bad_tier = True
                        break
                    hits.append((cond, a["v"], a["lab"]))
            if not bad_tier and len(hits) == 1:
                cond, p, lab = hits[0]
                calc.append(f"{cond}; {q} × {_pl_amount(p)} = {_pl_amount(q * p)}")
                subjects.append((q * p, lab, None))
        for m in tiers:
            a = stated_at(m.start(1))
            if a and a["use"] is None:
                a["use"] = "op"

    # 5. the delivery fee added to the one total
    if len(subjects) == 1:
        free_st = [a for a in st if a["use"] is None]
        free_starts = [a["s"] for a in free_st]
        fee_matches = list(FEE.finditer(text))
        sent_alt_fee = {}
        sent_non_pln = {}

        def _sent_has_non_pln(sm_idx):
            res = sent_non_pln.get(sm_idx)
            if res is None:
                s_lo = bounds[sm_idx - 1] + 1 if sm_idx > 0 else 0
                s_hi = bounds[sm_idx] if sm_idx < len(bounds) else len(text)
                res = _NON_PLN_AMT.search(text, s_lo, s_hi) is not None
                sent_non_pln[sm_idx] = res
            return res

        def _window_amts(sm_idx, lo, hi):
            cands = []
            for idx_f in range(bisect_left(free_starts, lo), bisect_left(free_starts, hi)):
                a = free_st[idx_f]
                cands.append((a["s"], a["e"], a["v"]))
            for idx_fr in range(bisect_left(frac_starts, lo), bisect_left(frac_starts, hi)):
                cands.append((frac_starts[idx_fr], frac_ends[idx_fr], None))
            if _sent_has_non_pln(sm_idx):
                for nm in _NON_PLN_AMT.finditer(text, lo, hi):
                    ns_, ne_ = nm.start(), nm.end()
                    while ns_ > lo and (text[ns_ - 1].isdigit() or text[ns_ - 1] in ",."):
                        ns_ -= 1
                    while ne_ < hi and (text[ne_].isdigit() or text[ne_] in ",."):
                        ne_ += 1
                    cands.append((ns_, ne_, None))
            return cands

        def _is_competing_after(f_e, q_s, q_e, sent_hi):
            gap = _strip_parens(text[f_e:q_s])
            sep_pos = max(gap.rfind(","), gap.rfind(";"))
            last_clause = gap[sep_pos + 1:] if sep_pos >= 0 else gap
            if _FEE_UNREL_NOUN.search(last_clause):
                return False
            if _ALT_CONJ.search(last_clause):
                return True
            if sep_pos < 0 and _FEE_SLASH_ALT.match(gap):
                return True
            if _FEE_ALT_WORD.search(last_clause) and not FEE_SKIP_BETWEEN.search(last_clause):
                return True
            if not _HAS_LETTER.search(last_clause):
                after_q = text[q_e:min(sent_hi, q_e + 32)]
                asep = min((i for i in (after_q.find(","), after_q.find(";")) if i >= 0), default=len(after_q))
                after_q = after_q[:asep]
                if _FEE_ALT_WORD.search(after_q) and not _FEE_UNREL_NOUN.search(after_q):
                    return True
            return False

        def _has_competing_before(sm_idx, sent_lo, m, f):
            pre_lo = max(sent_lo, m.start() - 200)
            pre = text[pre_lo:m.start()]
            if "odbi" in pre.lower() and _FEE_PRE_PICKUP.search(_strip_parens(pre)):
                return True
            between_mf = None
            for p_s, p_e, p_v in _window_amts(sm_idx, pre_lo, m.start()):
                if p_v is not None and p_v == f["v"]:
                    continue
                after_p = text[p_e:m.start()]
                cut_p = min((i for i in (after_p.find(","), after_p.find(";")) if i >= 0), default=len(after_p))
                clause_after = after_p[:cut_p]
                if (_FEE_SHIP_WORD.search(clause_after)
                        and not _FEE_UNREL_NOUN.search(clause_after)
                        and not FEE_SKIP_BETWEEN.search(clause_after)):
                    return True
                if _FEE_PRE_ADJ_LINK.match(after_p):
                    if between_mf is None:
                        between_mf = _strip_parens(text[m.end():f["s"]])
                    if _ALT_CONJ.search(between_mf):
                        return True
                if cut_p == len(after_p):
                    clean_after = _strip_parens(after_p)
                    if not _FEE_UNREL_NOUN.search(clean_after) and (
                        _ALT_CONJ.search(clean_after) or _FEE_SLASH_ALT.match(clean_after)
                    ):
                        return True
                before_slice = text[pre_lo:p_s]
                bsep = max(before_slice.rfind(","), before_slice.rfind(";"))
                clause_before = before_slice[bsep + 1:] if bsep >= 0 else before_slice
                if (_FEE_SHIP_WORD.search(clause_before)
                        and not _FEE_UNREL_NOUN.search(clause_before)
                        and not FEE_SKIP_BETWEEN.search(clause_before)):
                    return True
            return False

        def _has_competing_after(sm_idx, sent_hi, f):
            post_hi = min(sent_hi, f["e"] + 200)
            for q_s, q_e, q_v in _window_amts(sm_idx, f["e"], post_hi):
                if q_v is not None and q_v == f["v"]:
                    continue
                if _is_competing_after(f["e"], q_s, q_e, sent_hi):
                    return True
            return False

        def _sent_has_alt_fee(sm_idx, lo, hi):
            key = (sm_idx, lo, hi)
            res = sent_alt_fee.get(key)
            if res is not None:
                return res
            seg = text[lo:hi]
            if "odbi" in seg.lower() and _FEE_PRE_PICKUP.search(_strip_parens(seg)):
                sent_alt_fee[key] = True
                return True
            cands = sorted(_window_amts(sm_idx, lo, hi))
            res = False
            for idx_a, (a_s, a_e, a_v) in enumerate(cands):
                before_a = text[lo:a_s]
                bsep = max(before_a.rfind(","), before_a.rfind(";"))
                clause_a = before_a[bsep + 1:] if bsep >= 0 else before_a
                if _FEE_UNREL_NOUN.search(clause_a) or FEE_SKIP_BETWEEN.search(clause_a):
                    continue
                for b_s, b_e, b_v in cands[idx_a + 1:]:
                    if a_v is not None and b_v is not None and a_v == b_v:
                        continue
                    if _is_competing_after(a_e, b_s, b_e, hi):
                        res = True
                        break
                if res:
                    break
            sent_alt_fee[key] = res
            return res

        fee_hits = []
        for m in fee_matches:
            f = first_free(m.end(), 30)
            if f:
                sm = sent(m.start())
                sent_start = bounds[sm - 1] + 1 if sm > 0 else 0
                sent_end = bounds[sm] if sm < len(bounds) else len(text)
                adj_cond = False
                if sm < len(bounds):
                    next_sm = sm + 1
                    for _ in range(2):
                        if next_sm < len(bounds) and not text[bounds[next_sm - 1] + 1:bounds[next_sm]].strip():
                            next_sm += 1
                        else:
                            break
                    ns = bounds[next_sm - 1] + 1
                    ne = min(bounds[next_sm] if next_sm < len(bounds) else len(text), ns + 250)
                    adj_cond = (_FEE_SHIP_WORD.search(text, ns, ne) is not None
                                and (FEE_COND_AFTER.search(text, ns, ne) is not None
                                     or _sent_has_alt_fee(next_sm, ns, ne)))
                if not adj_cond and sm > 0:
                    prev_sm = sm - 1
                    for _ in range(2):
                        p_lo = bounds[prev_sm - 1] + 1 if prev_sm > 0 else 0
                        if prev_sm > 0 and not text[p_lo:bounds[prev_sm]].strip():
                            prev_sm -= 1
                        else:
                            break
                    ps = bounds[prev_sm - 1] + 1 if prev_sm > 0 else 0
                    pe = min(bounds[prev_sm], ps + 250)
                    adj_cond = (_FEE_SHIP_WORD.search(text, ps, pe) is not None
                                and (FEE_COND_AFTER.search(text, ps, pe) is not None
                                     or _sent_has_alt_fee(prev_sm, ps, pe)))
                if (f["v"] < 0 or "\u2212" in text[m.end():f["s"]]
                        or FEE_FREE_BEFORE.search(text, max(sent_start, m.start() - 32), m.start())
                        or FEE_SKIP_BETWEEN.search(text, m.end(), f["s"])
                        or _FEE_BREAK_BETWEEN.search(text, m.end(), f["s"])
                        or (_FEE_NON_COST_OBJ.search(text, m.end(), f["s"])
                            and not _FEE_COST_WORD.search(text, m.start(), f["s"]))
                        or FEE_DO_BEFORE.search(text, m.end(), f["s"])
                        or SPEND_NON_TOTAL_PRE.search(text, m.end(), f["s"])
                        or FEE_PER_UNIT.match(text, f["e"], min(sent_end, f["e"] + 80))
                        or FEE_RANGE_OR_MUL_AFTER.match(text, f["e"], min(sent_end, f["e"] + 24))
                        or FEE_COND_AFTER.search(text, f["e"], min(sent_end, f["e"] + 200))
                        or _has_competing_before(sm, sent_start, m, f)
                        or _has_competing_after(sm, sent_end, f)
                        or adj_cond
                        or (subjects[0][1] and f["lab"] and subjects[0][1] != f["lab"])):
                    continue
                fee_hits.append(f)
        if fee_hits and len({f["v"] for f in fee_hits}) == 1:
            t = subjects[0][0]
            f0 = fee_hits[0]
            calc.append(f"{_pl_amount(t)} + {_pl_amount(f0['v'])} = {_pl_amount(t + f0['v'])}")
            for f in fee_hits:
                f["use"] = "op"

    # 6. net/gross of the labelled amounts and totals, for the one VAT rate stated
    for a in st:
        if a["use"] is None and a["lab"]:
            a["use"] = "subj"
            subjects.append((a["v"], a["lab"], a))
    vr = _vat_rates(text) if vat_rates is None else vat_rates
    k = 1 + Decimal(next(iter(vr))) / 100 if len(vr) == 1 else None
    pool = []  # (value, kind 0 subject / 1 other stated amount / 2 reference, group: no comparison inside a group)
    for g, (v, lab, src) in enumerate(subjects):
        pool.append((_q(v), 0, g))
        if k and lab:
            kk = str(k).replace(".", ",")
            d = v * k if lab == "netto" else v / k
            if src is None or src["v"] not in covered:
                calc.append(f"{_pl_amount(v)} {lab} {'×' if lab == 'netto' else '÷'} {kk} = {_pl_amount(d)} "
                            f"{'brutto' if lab == 'netto' else 'netto'}")
            pool.append((_q(d), 0, g))
    pool += [(v, 2, -1 - i) for i, v in enumerate(refs)]
    pool += [(a["v"], 1, -100 - i) for i, a in enumerate(st) if a["use"] is None]

    # 7. comparisons (symbols only)
    first = {}
    for x in pool:
        first.setdefault((x[0], x[1]), x)  # the first of each (value, kind), in pool order
    uniq = list(first.values())
    comps = []
    for _, i, j in _first_pairs(uniq, MAX_COMPARE):
        x, y = (uniq[i], uniq[j]) if uniq[i][1] <= uniq[j][1] else (uniq[j], uniq[i])
        op = ">" if x[0] > y[0] else "<" if x[0] < y[0] else "="
        comps.append(f"{_pl_amount(x[0])} {op} {_pl_amount(y[0])}")
    return calc, comps


def _first_pairs(uniq, k):
    """The first k of the sorted (n, i, j), i < j, n = how many of the two are other stated amounts (kind 1), of the
    pairs of different groups (pairs of two kind-1 amounts only when there are at most MAX_PLAIN of them), without
    building every pair: a text with thousands of amounts made all of their pairs (quadratic time and memory)."""
    plain = [i for i, x in enumerate(uniq) if x[1] == 1]
    other = [i for i, x in enumerate(uniq) if x[1] != 1]
    out = []
    for n in (0, 1, 2):
        if n == 2 and len(plain) > MAX_PLAIN:
            break
        for i, x in enumerate(uniq):
            need = n - (x[1] == 1)  # how many kind-1 amounts j adds
            if need not in (0, 1):
                continue
            js = plain if need else other
            for t in range(bisect_right(js, i), len(js)):
                j = js[t]
                if x[2] != uniq[j][2]:
                    out.append((n, i, j))
                    if len(out) == k:
                        return out
    return out


def facts(text):
    """The helper facts for a state, as a list of lines (empty if nothing to compute)."""
    lines = []
    ds = _dates(text)[:MAX_DATES]
    for d in ds:
        tag = WEEKDAYS[d.weekday()]
        h = holidays(d.year).get(d)
        if h:
            tag += f"; dzień ustawowo wolny od pracy ({h})"
        lines.append(f"{fmt(d)} to {tag}")
    for a, b in zip(ds, ds[1:]):
        n = (b - a).days
        lines.append(f"Od {fmt(a)} do {fmt(b)}: {abs(n)} dni ({'później' if n >= 0 else 'wcześniej'})")
    today = None
    for m in TODAY.finditer(text):
        today = _date_at(text, m.end())
        if today is not None:
            break
    if today is not None:
        for n in list(dict.fromkeys(int(g.group(1)) for g in AGO.finditer(text)
                                    if not _continues(text, g.start(1), g.group(1))
                                    and not (g.group(2) == "dzień" and int(g.group(1)) != 1)))[:MAX_DURATIONS]:
            try:
                before = today - timedelta(days=n)
            except OverflowError:  # before year 1: no fact rather than an HTTP 500
                continue
            lines.append(f"{n} dni przed {fmt(today)} to {fmt(before)}")
    durs = _durations(text)
    for d in ds[:3]:
        for n, unit in durs:
            one, many = UNIT_PL[unit]
            end = _plus(d, n, unit)
            if end is None:  # outside year 1..9999: no fact rather than an HTTP 500
                continue
            lines.append(f"{fmt(d)} + {n} {one if n == 1 else many} (kalendarzowo) = {fmt(end)} "
                         f"({WEEKDAYS[end.weekday()]})")
    vat_rates = _vat_rates(text)
    rates = sorted(vat_rates, reverse=True)
    covered = set()
    scanned_rates = _scan_rates(text)
    rate_at = {p for p, _ in scanned_rates[2]}  # an exchange rate is not an amount to put VAT on
    for m in [m for m in AMOUNT.finditer(text)
              if m.start() not in rate_at and not _is_fraction_denom(text, m.start(1))][:MAX_AMOUNTS]:
        x = _signed(text, m.start(1), _dec(m.group(1)))
        for r in rates:
            k = 1 + Decimal(r) / 100
            kk = str(k).replace(".", ",")
            try:
                with localcontext() as c:  # (exact to the grosz: at the default 28 digits an amount of about 24
                    c.prec = 120  # digits or more was rounded, 999...9 × 1,23 written as 1 230 000...000,00 zł)
                    gross, net = x * k, x / k
                line = f"{_pl_amount(x)} × {kk} = {_pl_amount(gross)}; {_pl_amount(x)} ÷ {kk} = {_pl_amount(net)}"
            except ArithmeticError:  # an amount of about 58 digits or more cannot be written to the grosz: no fact
                continue  # for it, rather than an HTTP 500
            lines.append(line)
            covered.add(x)
    try:
        with localcontext() as c:  # (exact to the grosz, as the VAT lines: their gross amounts are compared here)
            c.prec = 120
            calc, comps = _money(text, covered, vat_rates=vat_rates, scanned_rates=scanned_rates)
    except ArithmeticError:  # (as above: no money fact for such a state, rather than an HTTP 500)
        calc, comps = [], []
    room = max(0, MAX_TOTAL - len(lines))
    calc = calc[:room]
    return lines + calc + comps[:min(MAX_COMPARE, room - len(calc))]


def inject(state):
    """State with the helper facts appended (unchanged if there is nothing to compute)."""
    ls = facts(state)
    return state if not ls else state + "\n\n" + HEADER + "\n" + "\n".join(f"- {x}" for x in ls)
