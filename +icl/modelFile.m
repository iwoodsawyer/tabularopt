function filename = modelFile(options)
%MODELFILE Resolve the selected EpICL variant or explicit model override.
%   FILE = icl.modelFile(OPTIONS) returns the ONNX filename. ModelFile
%   overrides ModelSize and Latent when supplied. No download is performed.
if ~isempty(options.ModelFile)
    filename = options.ModelFile;
    return
end
root = fileparts(fileparts(mfilename('fullpath')));
if strcmp(options.SurrogateModel,'kumo-epi')
    filename = fullfile(root,'models','kumo-epi-small.onnx');
    return
end
prefix = 'epicl-';
if options.Latent
    prefix = 'epicl-lat-';
end
filename = fullfile(root,'models',[prefix options.ModelSize '.onnx']);
end
