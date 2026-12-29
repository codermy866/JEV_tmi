def objective(m,loss,reg,*unused):
    return loss,reg if m!='NoVar' else reg*0
