"""Keep the hashed training source unchanged. Empty final batches still need a CSV header."""
import sys,csv
import air_cf as c
from train import write_rows
def output(path,rows):
    if rows:return write_rows(path,rows)
    with open(path,'w',newline='',encoding='utf8') as f:
        csv.writer(f).writerow(['step','lane','scene','length','result','reward','kills','deaths'])
if __name__=='__main__':
    c.write_rows=output
    c.run(sys.argv[2],c.END,float('inf'))
