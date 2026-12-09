from time import sleep
import sys
import shutil

black = "\033[30m"
red = "\033[31m"
green = "\033[32m"
yellow = "\033[33m"
blue = "\033[34m"
magenta = "\033[35m"
cyan = "\033[36m"
white = "\033[37m"
bright_black = "\033[90m"
bright_red = "\033[91m"
bright_green = "\033[92m"
bright_yellow = "\033[93m"
bright_blue = "\033[94m"
bright_magenta = "\033[95m"
bright_cyan = "\033[96m"
bright_white = "\033[97m"
bg_black = "\033[40m"
bg_red = "\033[41m"
bg_green = "\033[42m"
bg_yellow = "\033[43m"
bg_blue = "\033[44m"
bg_magenta = "\033[45m"
bg_cyan = "\033[46m"
bg_white = "\033[47m"
bg_bright_black = "\033[100m"
bg_bright_red = "\033[101m"
bg_bright_green = "\033[102m"
bg_bright_yellow = "\033[103m"
bg_bright_blue = "\033[104m"
bg_bright_magenta = "\033[105m"
bg_bright_cyan = "\033[106m"
bg_bright_white = "\033[107m"
bold = "\033[1m"
dim = "\033[2m"
italic = "\033[3m"
underline = "\033[4m"
blink = "\033[5m"
blink_fast = "\033[6m"
reverse = "\033[7m"
hidden = "\033[8m"
strikethrough = "\033[9m"
framed = "\033[51m"
encircled = "\033[52m"
overlined = "\033[53m"
normal_intensity = "\033[22m"
no_italic = "\033[23m"
no_underline = "\033[24m"
no_blink = "\033[25m"
no_reverse = "\033[27m"
no_hidden = "\033[28m"
no_strikethrough = "\033[29m"
reset = "\033[0m"
clear = "\033[2J\033[3J"
orelse = underline + "OR ELSE" + no_underline
class rgb:
    def __init__(self):
        pass
    @staticmethod
    def foreground(r, g, b):
        return f"\033[38;2;{r};{g};{b}m"
    @staticmethod
    def background(r, g, b):
        return f"\033[48;2;{r};{g};{b}m"
def cursor(r = 1, c = 1):
    return f"\033[{r};{c}H"
def printt(text, tme=0.05):
    for char in text:
        print(char, end='', flush=True)
        sleep(tme)
    if not text.endswith('\n'):
        print()
def print_lines(text, time=0.1):
    lines = text.splitlines()
    for line in lines:
        print(line, end='\n', flush=True)
        sleep(time)
def inputt(prompt, delay=0.05):
    for char in prompt:
        sys.stdout.write(char)
        sys.stdout.flush()
        sleep(delay)
    user_input = input()
    sys.stdout.write('\r' + ' ' * (len(prompt) + len(user_input)) + '\r')
    sys.stdout.flush()
    return user_input
def getsize():
    #ROWS: 24  COLUMNS: 128
    return (shutil.get_terminal_size().lines, shutil.get_terminal_size().columns)
def fill(color, offset=0, cust_rows = 0):
    rows, columns = getsize()
    rows = max(rows, cust_rows)
    print(clear + cursor(1, 1), end="")
    out = color
    for _ in range(rows - offset):
        out += " " * columns + "\n"
    out += reset
    out += cursor(1, 1)
    print(out, end="")
def Table(headers, rows, time=0.3, header_style=bg_yellow+green+underline, row_style=green+bg_bright_cyan+underline, line=blue+bold+" | "):
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(cell)))
    header_line = header_style
    for i, h in enumerate(headers):
        header_line += f"{h}{' ' * (col_widths[i] - len(h))}"
        if i < len(headers) - 1:
            header_line += line + reset + header_style + normal_intensity
    print(header_line + reset)
    sleep(time)
    for row in rows:
        row_line = row_style
        for i, cell in enumerate(row):
            row_line += f"{cell}{' ' * (col_widths[i] - len(str(cell)))}"
            if i < len(row) - 1:
                row_line += line + reset + row_style
        print(row_line)
        sleep(time)
    print(reset, end="")